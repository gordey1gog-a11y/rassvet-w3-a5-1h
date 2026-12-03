"""Blinded fold-local feature-bin encodings and additive outcome summaries. No rule selection."""
from pathlib import Path
import gzip,hashlib,json,sys,zlib
import numpy as np
import pandas as pd
from feature_reductions import rotated,sha,SEAL,HOUR

def noise(t,s):
    seed=zlib.crc32(s.encode())
    ordinal=(t//HOUR).astype("uint64");out={}
    for k in range(50):
        v=ordinal+np.uint64((k+1)*1013904223+seed)
        v=(v^(v>>np.uint64(30)))*np.uint64(13787848793156543929)
        v=(v^(v>>np.uint64(27)))*np.uint64(10723151780598845931)
        v=((v^(v>>np.uint64(31)))>>np.uint64(11)).astype("float64")*2**-53
        out[f"H5_NOISE_{k+1:02d}"]=v.astype("float32")
    return out

def main(s):
    out=Path("cells");out.mkdir(exist_ok=True)
    b=Path("reference");economic=Path("economic")
    x=pd.read_parquet(next(b.rglob(s+".features.parquet")))
    x=x.drop(columns=["F_1h__GARCH__n128_utc_month_qml"],errors="ignore")
    x=x.join(pd.read_parquet(next(Path("repair").rglob(s+".garch.parquet"))))
    x=x.replace([np.inf,-np.inf],np.nan).astype("float32")
    t=x.index.to_numpy(dtype="datetime64[ms]").view("int64");assert t.max()<=SEAL
    l=pd.read_parquet(economic/(s+".labels.parquet"))
    if not l.index.equals(x.index):raise ValueError("Clock mismatch")
    gross=l.gross_4.to_numpy();cash=l.funding_long_strict_4.to_numpy()
    y=np.column_stack([gross-16-cash,-gross-16+cash])
    with gzip.open(economic/(s+".quantiles.json.gz"),"rt") as file:edges=json.load(file)
    names=list(x.columns);proof={c:sha(x[c].to_numpy(dtype="<f4")) for c in names}
    controls=noise(t,s);h5names=names+list(controls)
    folds=[]
    for q in x.index.tz_localize(None).to_period("Q").unique():
        key=str(q)
        if key not in edges["edges"]:continue
        train=t+4*HOUR<q.start_time.value//1000000
        test=(t>=q.start_time.value//1000000)&(t+4*HOUR<(q+1).start_time.value//1000000)
        qi=np.flatnonzero(test);ti=np.flatnonzero(train)
        if not len(qi) or not len(ti):continue
        folds.append(key);cut=edges["edges"][key]
        code=np.full((len(qi),len(names)),255,dtype="uint8")
        for j,c in enumerate(names):
            if c not in cut:continue
            val=x[c].to_numpy()[qi];ok=np.isfinite(val)
            code[ok,j]=np.searchsorted(cut[c],val[ok],side="right")
        ry=rotated(y[qi],t[qi],s,False)
        np.savez_compressed(out/(key+".cell.npz"),codes=code,labels=ry,t=t[qi])
        h=np.zeros((len(h5names),10,8))
        for j,c in enumerate(h5names):
            v=controls[c] if c in controls else x[c].to_numpy()
            ok=np.isfinite(v[ti])&np.isfinite(y[ti]).all(axis=1)
            if ok.sum()<2:continue
            tv=v[ti][ok]
            if tv.min()==tv.max():continue
            bounds=np.unique(np.quantile(tv.astype(float),np.arange(.1,1,.1)))
            for ids,off in [(ti[ok],0),(qi[np.isfinite(v[qi])&np.isfinite(y[qi]).all(axis=1)],3)]:
                bins=np.searchsorted(bounds,v[ids],side="right")
                h[j,:,off]=np.bincount(bins,minlength=10)
                for side in range(2):
                    h[j,:,off+side+1]=np.bincount(bins,weights=y[ids,side],minlength=10)
                    if off==3:h[j,:,6+side]=np.bincount(bins,weights=y[ids,side]>0,minlength=10)
        np.savez_compressed(out/(key+".h5.npz"),values=h)
    canon=y.astype("<f8").copy();canon[np.isnan(canon)]=np.nan
    record=dict(coin=s,n=len(t),columns=names,h5columns=h5names,feature_sha=proof,clock_sha=sha(t.astype("<i8")),label_sha=sha(canon),last_ms=int(t[-1]),folds=folds)
    record["files"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.npz"))}
    (out/"receipt.json").write_text(json.dumps(record))
if __name__=="__main__":main(sys.argv[1])
