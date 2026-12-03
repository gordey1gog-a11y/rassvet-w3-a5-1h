"""Arithmetic reductions on sealed features and predeclared calendar-day label rotations."""
from pathlib import Path
import gzip,hashlib,json,sys,zlib
import numpy as np
import pandas as pd
from numba import njit
SEAL=1763164799999
HOUR=3600000
DAY=24*HOUR

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def bits(x,dest):
    n=len(x);k=len(x.columns)
    out=np.zeros((3,n,(k+7)//8),dtype=np.uint8)
    for start in range(0,k,32):
        v=x.iloc[:,start:start+32]
        hist=v.rolling("30D",closed="left",min_periods=2)
        z=(v-hist.mean())/hist.std().replace(0,np.nan)
        z.loc[z.index<z.index[0]+pd.Timedelta(days=30)]=np.nan
        for arm,flag in enumerate([z.ge(2),z.le(-2),z.notna()]):
            active=flag.rolling("30h",closed="left",min_periods=1).max().fillna(0).to_numpy(dtype=bool)
            pack=np.packbits(active,axis=1,bitorder="little")
            out[arm,:,start//8:start//8+pack.shape[1]]=pack
    np.savez_compressed(dest/"abnormal.npz",pos=out[0],neg=out[1],known=out[2])

def rotated(y,t,s,real_only):
    result=np.zeros((len(t),1 if real_only else 21,3))
    days=t//DAY
    span=int(days.max()-days.min()+1)
    salt=zlib.crc32(s.encode())
    for i in range(result.shape[1]):
        if not i:p=np.arange(len(t))
        elif span<2:p=np.full(len(t),-1)
        else:
            shift=np.random.default_rng(salt+i).integers(1,span)
            target=(((days-days.min()+shift)%span)+days.min())*DAY+t%DAY
            p=pd.Index(t).get_indexer(target)
        valid=(p>=0)&np.isfinite(y[np.maximum(p,0)]).all(axis=1)
        result[valid,i,:2]=y[p[valid]];result[valid,i,2]=1
    return result

@njit(cache=True)
def aggregate(code,positions,labels):
    out=np.zeros((10,labels.shape[1],3))
    for j in range(len(code)):
        for seed in range(labels.shape[1]):
            for side in range(3):
                out[code[j],seed,side]+=labels[positions[j],seed,side]
    return out

def main(s,strict=False):
    dest=Path("strict" if strict else "reductions");dest.mkdir(exist_ok=True)
    base=Path("reference");economic=Path("economic")
    x=pd.read_parquet(next(base.rglob(s+".features.parquet")))
    x=x.drop(columns=["F_1h__GARCH__n128_utc_month_qml"],errors="ignore")
    x=x.join(pd.read_parquet(next(Path("repair").rglob(s+".garch.parquet"))))
    x=x.replace([np.inf,-np.inf],np.nan).astype("float32")
    data=x.to_numpy(dtype="float32")
    t=x.index.to_numpy(dtype="datetime64[ms]").view("int64");assert t.max()<=SEAL
    l=pd.read_parquet(economic/(s+".labels.parquet"))
    if not l.index.equals(x.index):raise ValueError("Feature/outcome index mismatch")
    gross=l.gross_4.to_numpy();cash=l["funding_long_strict_4" if strict else "funding_long_marked_4"].to_numpy()
    y=np.column_stack([gross-16-cash,-gross-16+cash])
    with gzip.open(economic/(s+".quantiles.json.gz"),"rt") as file:edges=json.load(file)
    names=list(x.columns);proof={c:sha(x[c].to_numpy(dtype="<f4")) for c in names}
    if not strict:bits(x,dest)
    for key,cut in edges["edges"].items():
        lag=key.endswith("-lag")
        q=pd.Period(key.split("-lag")[0],freq="Q")
        ti=np.flatnonzero(t+4*HOUR<q.start_time.value//1000000)
        if not len(ti):continue
        labels=rotated(y[ti],t[ti],s,lag)
        all_sums=np.zeros((len(names),10,labels.shape[1],3))
        support=np.zeros((len(names),10),dtype="int64")
        for k,name in enumerate(names):
            if name not in cut:continue
            val=data[ti,k] if not lag else np.where((ti>0)&(t[ti]-t[np.maximum(0,ti-1)]==HOUR),data[np.maximum(0,ti-1),k],np.nan)
            use=np.flatnonzero(np.isfinite(val))
            g=np.searchsorted(cut[name],val[use],side="right").astype("int8")
            support[k]=np.bincount(g,minlength=10)
            all_sums[k]=aggregate(g,use,labels)
        np.savez_compressed(dest/(key+".npz"),totals=all_sums,support=support)
    y_bytes=y.astype("<f8").copy();y_bytes[np.isnan(y_bytes)]=np.nan
    manifest=dict(coin=s,n=len(t),columns=names,feature_sha=proof,clock_sha=sha(t.astype("<i8")),label_sha=sha(y_bytes),last_ms=int(t[-1]),folds=list(edges["edges"]))
    (dest/"receipt.json").write_text(json.dumps(manifest))
if __name__=="__main__":main(sys.argv[1])
