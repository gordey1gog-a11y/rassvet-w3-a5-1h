"""Build hourly research panels from verified public minute releases."""
import argparse, hashlib, importlib.util, io, json, os, re, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from hourly import SEAL, factors, permitted, session

HOUR=3600000
RELEASE="https://github.com/777gordey/rassvet-study/releases/download"
def utc(x): return pd.to_datetime(x,unit="ms",utc=True)
def millis(x): return pd.DatetimeIndex(x).to_numpy(dtype="datetime64[ms]").view("int64")
def verified_module(name,url,digest):
    res=session.get(url,timeout=60)
    res.raise_for_status()
    if hashlib.sha256(res.content).hexdigest()!=digest: raise ValueError(f"{name} source digest changed")
    path=Path(name+".py")
    path.write_bytes(res.content)
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def download(url,path):
    with session.get(url,stream=True,timeout=180) as r:
        r.raise_for_status()
        with path.open("wb") as out:
            for buf in r.iter_content(2**20): out.write(buf)
def prior(sym):
    base=f"{RELEASE}/events-v1-{sym}/"
    r=session.get(base+f"minutes_{sym}_complete.json",timeout=60)
    if r.status_code==404:
        from extension import build_years
        starts={"1000RATSUSDT":"2023-12","1000SATSUSDT":"2023-12","ARKMUSDT":"2023-07","PENDLEUSDT":"2023-07","JTOUSDT":"2023-12","ARUSDT":"2021-09","RSRUSDT":"2020-10","TIAUSDT":"2023-10","FETUSDT":"2023-01"}
        if sym not in starts: raise ValueError(f"No bounded minute receipt for {sym}")
        yield from build_years(sym,starts[sym])
        return
    r.raise_for_status()
    cert=r.json()
    if cert["symbol"]!=sym or cert["guard_blocked"]: raise ValueError("Invalid minute receipt")
    for year,entry in sorted(cert["years"].items()):
        if not (2017<=int(year)<=2025 and entry["asset"]==f"minutes_{sym}_{year}.parquet"): raise ValueError("Unknown sealed partition")
        path=Path(entry["asset"])
        if not path.exists(): download(base+path.name,path)
        yield path,int(entry["rows"])
def load_minutes(p,n,cols):
    f=pd.read_parquet(p,columns=cols)
    if len(f)!=n: raise ValueError("Minute count differs")
    # Prior release uses next minute's boundary to describe the just-closed minute.
    f.index=pd.DatetimeIndex(f.index)-pd.Timedelta(milliseconds=1)
    assert millis(f.index).max()<=SEAL
    if f.index.tz is None or f.index.has_duplicates or not f.index.is_monotonic_increasing: raise ValueError("Invalid UTC minute index")
    return f
def settlements(sym,first):
    out=[]
    for mo in pd.period_range(pd.Timestamp(first).strftime("%Y-%m"),"2025-10",freq="M"):
        m=str(mo)
        assert permitted(m)
        u=f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip"
        d=session.get(u+".CHECKSUM",timeout=30)
        if d.status_code==404: continue
        d.raise_for_status()
        r=session.get(u,timeout=60)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest()!=d.text.split()[0].lower(): raise ValueError("Funding checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            with z.open(z.namelist()[0]) as mfile: a=pd.read_csv(mfile)
        a=a.rename(columns={"calc_time":"t","last_funding_rate":"funding_rate"})
        assert a.t.max()<=SEAL
        out.append(a[["t","funding_rate","funding_interval_hours"]])
    for url in (f"{RELEASE}/inputs-night/funding_20251101_14.csv","https://raw.githubusercontent.com/gordey1gog-a11y/rassvet-w3-a2-1m/main/november.csv"):
        r=session.get(url,timeout=30)
        if r.ok and hashlib.sha256(r.content).hexdigest()=="08b8ef68f7a4cf1fe56501911702d99d430b53b9859c7fa297b69b569c8c8604":
            n=pd.read_csv(io.BytesIO(r.content))
            n=n.loc[n.symbol.eq(sym)&n.status.eq("OK")].rename(columns={"fundingTime":"t","fundingRate":"funding_rate"})
            out.append(n[["t","funding_rate"]])
            break
    if not out: return pd.DataFrame(columns=["funding_rate","funding_interval_hours"],index=utc([]))
    f=pd.concat(out,ignore_index=True).sort_values("t")
    assert f.t.max()<=SEAL
    if f.t.duplicated().any(): raise ValueError("Funding timestamp duplicate")
    f.index=utc(f.t)
    interval=f.get("funding_interval_hours",pd.Series(np.nan,index=f.index))
    f["funding_interval_hours"]=interval.fillna(f.t.diff().div(HOUR).round(2))
    return f[["funding_rate","funding_interval_hours"]]
def context(sym):
    chunks=[load_minutes(p,n,["close"]).close for p,n in prior(sym)]
    return pd.concat(chunks).sort_index() if chunks else None
def process(sym,official,lib,canonical,ctx):
    frames=[]
    carry=pd.DataFrame()
    shared=[]
    for path,n in prior(sym):
        minute=load_minutes(path,n,["open","high","low","close","volume","quote_volume","trades","taker_buy_volume","taker_buy_quote","mark_price","index_price"])
        if not frames: funding=settlements(sym,minute.index[0])
        base=pd.concat([carry,minute])
        cf=canonical.shared_factors(base,settlements=funding.funding_rate)
        end=(cf.index.minute==59)&(cf.index>=minute.index.min())
        shared.append(cf.loc[end])
        carry=base.iloc[-2880:].copy()
        minute["minutes"]=1
        minute["flow"]=2*minute.taker_buy_quote-minute.quote_volume
        minute["burst_absflow"]=minute.flow.abs()
        minute["burst_volume"]=minute.quote_volume
        minute["large_minute_direction"]=np.sign(minute.flow)
        hour=utc((millis(minute.index)//HOUR+1)*HOUR-1)
        agg=dict(open="first",high="max",low="min",close="last",volume="sum",quote_volume="sum",trades="sum",taker_buy_volume="sum",taker_buy_quote="sum",minutes="sum",flow="last",burst_absflow="max",burst_volume="max",mark_price="last",index_price="last")
        b=minute.groupby(hour).agg(agg).rename(columns={"flow":"last_min_flow"})
        # Last-minute mark and index only. Do not silently use older quotes at the close.
        for c in ("mark_price","index_price"):
            b[c]=minute.loc[minute.index.minute==59,c].reindex(b.index)
        frames.append(b)
        print("minute-receipt",sym,path.name,len(minute),flush=True)
    if not frames: raise RuntimeError(f"No verified minutes release for {sym}")
    b=pd.concat(frames)
    if b.index.has_duplicates: raise ValueError("Duplicate UTC hours")
    b=b[b.minutes.eq(60)].copy()
    if official is None:
        official=pd.DataFrame(columns=["minutes","open","high","low","close"],index=pd.Index([],dtype="int64"))
    official=official.loc[official.minutes.eq(60)].copy()
    official.index=utc(official.index)
    common=official.index.intersection(b.index)
    if len(common):
        if not np.allclose(b.loc[common,["open","high","low","close"]],official.loc[common,["open","high","low","close"]],rtol=1e-11,atol=1e-12):
            raise ValueError(f"OHLC archive reconciliation failed for {sym}")
    f=funding
    b["funding_rate"]=f.funding_rate.reindex(b.index,method="ffill",tolerance=pd.Timedelta(hours=8,minutes=1))
    b["funding_change"]=f.funding_rate.diff().reindex(b.index,method="ffill",tolerance=pd.Timedelta(hours=8,minutes=1))
    b["count"]=b.trades
    b["taker_buy_quote_volume"]=b.taker_buy_quote
    b=b.join(pd.concat(shared))
    # Catalogue inputs use the exclusive interval boundary internally.
    # Return every emitted row to its physical close before external joins.
    step=pd.Timedelta(milliseconds=1)
    cctx={k:v.set_axis(v.index+step) for k,v in ctx.items() if v is not None}
    x=lib.feature_frame(b.set_axis(b.index+step),"1h",context=cctx)
    x.index=x.index-step
    x=x.loc[:,~x.columns.str.match(r"F_1h__CVD__.*segment")].copy()
    for lag in (1,3,10,30):
        x[f"F_1h__CVD__window_{lag}"]=(2*b.taker_buy_volume-b.volume).rolling(lag).sum().where(b.index.to_series().diff(lag-1).eq(pd.Timedelta(hours=lag-1)))
    for c in shared[0]:
        x["F_1h__"+c]=b[c]
    for c in ("burst_volume","burst_absflow","last_min_flow","funding_rate"):
        x["F_1h__"+c.upper()+"__native"]=b[c]
    for c,v in factors(b).items():
        if c not in b: x["F_1h__A5__"+c]=v
    for tf,fmt in [("day","D"),("week","W-SUN"),("month","M"),("year","Y")]:
        key=b.index.tz_localize(None).to_period(fmt)
        gr=b.groupby(key)
        count=gr.close.count()
        expected=pd.Series([(k.end_time.normalize()-k.start_time.normalize()).days*24+24 for k in count.index],index=count.index)
        for side,values in [("low",gr.low.min()),("high",gr.high.max())]:
            level=pd.Series((key-1).map(values.where(count.eq(expected))),index=b.index)
            x[f"F_1h__LEVEL_{tf.upper()}__dist_{side}"]=(b.close/level-1)*10000
            beyond=(b.low/level-1)*10000 if side=="low" else (b.high/level-1)*10000
            x[f"F_1h__LEVEL_{tf.upper()}__sweep_{side}"]=beyond.where((b.close>level)&(beyond<0) if side=="low" else (b.close<level)&(beyond>0),0.).where(level.notna())
    out=Path("panels")
    out.mkdir(exist_ok=True)
    for name,obj in [("features",x.astype("float32")),("native",b),("funding",f)]:
        obj.to_parquet(out/f"{sym}.{name}.parquet",compression="zstd")
    rows=[]
    groups={}
    for c in x: groups.setdefault(c.split("__")[1],[]).append(c)
    for yr,vals in x.groupby(x.index.year):
        def row(fam,has):
            ok=has.index[has]
            rows.append(dict(coin=sym,year=yr,family=fam,rows_available=len(ok),share_non_null=len(ok)/len(vals),first_ts=ok.min() if len(ok) else None,last_ts=ok.max() if len(ok) else None,status="EMPTY" if not len(ok) else "OK" if len(ok)==len(vals) else "PARTIAL",eligible_hours=len(vals)))
        for fam,cols in groups.items(): row(fam,vals[cols].notna().any(axis=1))
        z=b.reindex(vals.index)
        for fam,cols in {"L1":["close"],"L2":[],"L3":[],"L4":[],"L5":["funding_rate"],"L6":["mark_price","index_price"],"L7":[],"L8":[]}.items():
            row(fam,z.reindex(columns=cols).notna().any(axis=1))
    pd.DataFrame(rows).to_csv(out/f"{sym}.roll.csv",index=False)
    print("verified hourly close overlap",sym,len(common),"panel",len(b),len(x.columns),flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("symbol")
    args=ap.parse_args()
    sym=args.symbol
    assert re.fullmatch(r"[A-Z0-9]+USDT",sym)
    lib=verified_module("catalogue","https://raw.githubusercontent.com/777gordey/rassvet-study/9beb7b51089429019d4ddd9077d2d9e60305f571/study_features.py","21d1ac9e06d626763995fcea0fd09cbeb8b7958934867bddd831fbfa2f5f1de0")
    canonical=verified_module("minute_factors","https://raw.githubusercontent.com/gordey1gog-a11y/rassvet-w3-a2-1m/main/factors.py","876e6e6f0bc93cf04f2d1315299d9ff659f620bd60fac3e4d52430ea6cea397e")
    ctx={s:context(s.upper()+"USDT") for s in ("btc","eth")}
    paths=list(Path("official").rglob(sym+".parquet"))
    if len(paths)>1: raise ValueError(paths)
    process(sym,pd.read_parquet(paths[0]) if paths else None,lib,canonical,ctx)
if __name__=="__main__": main()

