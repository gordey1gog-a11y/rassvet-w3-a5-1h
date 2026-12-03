"""Prepare price and funding outcomes and feature-only quantile boundaries. No strategy selection."""
import argparse,gzip,hashlib,json,tempfile,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from hourly import SEAL,COLS,session,permitted
from panel import millis
H=3600000
EXPECTED="2f5f8695fa8468be4fc4b562780b5893a32dda62ece45b98b1497e94464c46f1"
def marks(s,f):
    slots=(f.ts.to_numpy()//60000)*60000
    for p in pd.period_range(f.index[0].strftime("%Y-%m"),"2025-11",freq="M"):
        month=str(p)
        days=[month] if month!="2025-11" else [f"2025-11-{d:02}" for d in range(1,15)]
        for stamp in days:
            assert permitted(stamp)
            i=np.flatnonzero(f.index.strftime("%Y-%m" if len(stamp)==7 else "%Y-%m-%d")==stamp)
            if not len(i):continue
            base="monthly" if len(stamp)==7 else "daily"
            url=f"https://data.binance.vision/data/futures/um/{base}/markPriceKlines/{s}/1m/{s}-1m-{stamp}.zip"
            ch=session.get(url+".CHECKSUM",timeout=30)
            if ch.status_code==404:continue
            ch.raise_for_status()
            with tempfile.TemporaryFile() as tmp,session.get(url,timeout=120,stream=True) as resp:
                resp.raise_for_status();sha=hashlib.sha256()
                for buf in resp.iter_content(2**20):sha.update(buf);tmp.write(buf)
                if sha.hexdigest()!=ch.text.split()[0].lower():raise ValueError("Mark archive digest mismatch")
                tmp.seek(0)
                with zipfile.ZipFile(tmp) as z,z.open(z.namelist()[0]) as src:
                    for part in pd.read_csv(src,names=COLS,header=None,usecols=[0,1,2,3,6],chunksize=10000,low_memory=False):
                        v=part.loc[part.end.astype(str).str.fullmatch(r"[0-9]+")].apply(pd.to_numeric)
                        if not len(v):continue
                        assert v.end.max()<=SEAL
                        if not (v.end-v.t).eq(59999).all() or v.t.duplicated().any():raise ValueError("Mark clock invalid")
                        take=i[(slots[i]>=v.t.min())&(slots[i]<=v.t.max())]
                        if not len(take):continue
                        u=v.set_index("t").reindex(slots[take])
                        for c in ("open","low","high"):f.iloc[take,f.columns.get_loc("archive_"+c)]=u[c].to_numpy()
def main():
    parser=argparse.ArgumentParser();parser.add_argument("symbol");s=parser.parse_args().symbol
    root=Path("reference");out=Path("economic");out.mkdir(exist_ok=True)
    b=pd.read_parquet(next(root.rglob(s+".native.parquet")))
    x=pd.read_parquet(next(root.rglob(s+".features.parquet")))
    x=x.drop(columns=["F_1h__GARCH__n128_utc_month_qml"],errors="ignore")
    x=x.join(pd.read_parquet(next(Path("repair").rglob(s+".garch.parquet"))))
    assert b.index.equals(x.index)
    public=Path("a5_public_funding_v1.parquet")
    if hashlib.sha256(public.read_bytes()).hexdigest()!=EXPECTED:raise ValueError("Public event bundle changed")
    f=pd.read_parquet(public,filters=[("symbol","==",s)]).sort_values("ts").copy()
    f["mark"]=pd.to_numeric(f.mark,errors="coerce").where(lambda v:v>0)
    f.index=pd.to_datetime(f.ts,unit="ms",utc=True)
    archived=pd.read_parquet(next(root.rglob(s+".funding.parquet")))
    missed=archived.index.difference(f.index)
    common=archived.index.intersection(f.index)
    if not np.allclose(archived.loc[common,"funding_rate"],f.loc[common,"rate"],atol=1.e-10,rtol=0):raise ValueError("Rate reconciliation")
    if len(missed):
        add=pd.DataFrame({"ts":millis(missed),"rate":archived.loc[missed,"funding_rate"],"mark":np.nan,"symbol":s},index=missed);f=pd.concat([f,add]).sort_index()
    assert f.ts.max()<=SEAL
    for c in ("open","low","high"):f["archive_"+c]=np.nan
    marks(s,f)
    f["price_used"]=f.mark.fillna(f.archive_open)
    f["price_low"]=f.mark.fillna(f.archive_low);f["price_high"]=f.mark.fillna(f.archive_high)
    f["proxy"]=f.mark.isna()&f.price_used.notna()
    f.to_parquet(out/(s+".valuation.parquet"),compression="zstd")
    t=millis(b.index);assert t.max()<=SEAL
    st=f.ts.to_numpy()
    a=np.searchsorted(st,t+1,side="right")
    cash=lambda v:np.r_[0.,np.cumsum(np.nan_to_num(v)*f.rate)]
    known=lambda v:np.r_[0,np.cumsum((~np.isfinite(v))&(f.rate!=0))]
    labels=pd.DataFrame(index=b.index)
    for h in (1,4,16,64):
        z=np.searchsorted(st,t+h*H,side="right")
        p=b.open.shift(-1)
        valid=(b.index.to_series().shift(-h)-b.index.to_series()).eq(pd.Timedelta(hours=h))
        gross=10000*(b.close.shift(-h)/p-1)
        labels[f"gross_{h}"]=gross.where(valid)
        for tag,v in [("strict",f.mark),("marked",f.price_used)]:
            v=v.to_numpy();pc=cash(v);missing=known(v)
            pay=(10000*(pc[z]-pc[a])/p).where(valid&(missing[z]==missing[a])&(t+1>=st[0])&(t+h*H<=SEAL))
            labels[f"funding_long_{tag}_{h}"]=pay
        labels[f"settlements_{h}"]=z-a
    labels.to_parquet(out/(s+".labels.parquet"),compression="zstd")
    calendar=b.index.tz_localize(None).to_period("Q")
    hashes={c:hashlib.sha256(x[c].to_numpy(dtype="<f4").tobytes()).hexdigest() for c in x}
    edges={}
    for q in calendar.unique():
        boundary=q.start_time.tz_localize("UTC")
        if boundary<b.index[0]+pd.DateOffset(years=1):continue
        train=t+4*H<boundary.value//1000000
        if not train.any():continue
        for shifted in (False,True):
            source=x.shift(1) if shifted else x
            if shifted:source.loc[np.r_[True,np.diff(t)!=H],:]=np.nan
            values={}
            for c in x:
                data=source.loc[train,c].dropna().to_numpy(dtype=float)
                if len(data) and data.min()<data.max():values[c]=np.unique(np.quantile(data,np.arange(1,10)/10)).tolist()
            edges[str(q)+("-lag" if shifted else "")]=values
    with gzip.open(out/(s+".quantiles.json.gz"),"wt",encoding="utf8") as file:json.dump({"feature_hashes":hashes,"edges":edges},file)
    (out/(s+".economic.json")).write_text(json.dumps({"coin":s,"rows":len(b),"settlements":len(f),"overlap":len(common),"archive_only":len(missed),"public_source":EXPECTED,"strict_prices":int(f.mark.notna().sum()),"proxy_prices":int(f.proxy.sum()),"unvalued":int(f.price_used.isna().sum()),"first_ms":int(t.min()),"last_ms":int(t.max()),"edges_folds":len(edges)//2}))
if __name__=="__main__":main()
