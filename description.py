from pathlib import Path
import json
import os
import sys
import pandas as pd
import numpy as np
HOUR=3600000
CACHE=Path("panels")
ROOT=Path("descriptive")
ROOT.mkdir(exist_ok=True)
def ms(i): return pd.DatetimeIndex(i).to_numpy(dtype="datetime64[ms]").view("int64")
def utc(v): return pd.to_datetime(v,unit="ms",utc=True)
from dataclasses import dataclass
from numba import njit
@njit
def scan(close, threshold):
    result=[]
    side=0
    hi=0
    lo=0
    for i in range(1,len(close)):
        if close[i]>=close[hi]: hi=i
        if close[i]<=close[lo]: lo=i
        if not np.isfinite(threshold[i]) or threshold[i]<=0: continue
        if side<=0 and i>lo and (close[i]/close[lo]-1)*10000>=threshold[i]:
            result.append((lo,i,1))
            side=1
            hi=i
        elif side>=0 and i>hi and (1-close[i]/close[hi])*10000>=threshold[i]:
            result.append((hi,i,-1))
            side=-1
            lo=i
    return result
def turn_rows(s,b):
    ticks=ms(b.index)
    a=b.close.to_numpy()
    atr=pd.concat([b.high-b.low,(b.high-b.close.shift()).abs(),(b.low-b.close.shift()).abs()],axis=1).max(axis=1)
    cuts={f"bp{v}":np.full(len(b),float(v)) for v in (30,60,100,200,400)}
    atr_bp=(atr.rolling(14).mean()/b.close*10000).to_numpy()
    cuts.update({f"atr{v}":atr_bp*v for v in (1,2,3,5)})
    edges=np.r_[0,np.flatnonzero(np.diff(ticks)!=HOUR)+1,len(b)]
    rows=[]
    for h,threshold in cuts.items():
        for start,end in zip(edges,edges[1:]):
            p=scan(a[start:end],threshold[start:end])
            for j,(pv,cf,d) in enumerate(p):
                pv+=start
                cf+=start
                nxt=p[j+1][0]+start if j+1<len(p) else -1
                leg=duration=pb=np.nan
                if nxt>=0:
                    path=a[pv:nxt+1]
                    adverse=1-path/np.maximum.accumulate(path) if d==1 else path/np.minimum.accumulate(path)-1
                    leg=d*(a[nxt]/a[pv]-1)*10000
                    duration=nxt-pv
                    pb=np.max(adverse)*10000
                rows.append((s,h,ticks[pv],ticks[cf],d,threshold[cf],leg,duration,pb,ticks[nxt] if nxt>=0 else None,nxt<0))
    return pd.DataFrame(rows,columns="coin threshold pivot_ts confirmation_ts direction threshold_bp leg_bp leg_hours deepest_pullback_bp next_pivot_ts censored".split())
def matched(ts,turn,seed=20261203):
    rng=np.random.default_rng(seed)
    idx=pd.DatetimeIndex(utc(ts))
    months=idx.year*12+idx.month
    matches=[]
    for h,g in turn.groupby("threshold",sort=False):
        references=np.searchsorted(ts,g.confirmation_ts)
        for k in np.unique(months[references]):
            positions=np.flatnonzero(months[references]==k)
            eligible=np.setdiff1d(np.flatnonzero(months==k),references)
            if eligible.size:
                controls=rng.choice(eligible,len(positions)*5,replace=eligible.size<len(positions)*5)
                matches.extend(zip(np.repeat(g.index.to_numpy()[positions],5),controls))
    return pd.DataFrame(matches,columns=["turn_id","row"])
def describe(s):
    f=pd.read_parquet(CACHE/(s+".features.parquet"))
    b=pd.read_parquet(CACHE/(s+".native.parquet"),columns=["open","high","low","close"])
    ts=ms(f.index)
    t=turn_rows(s,b)
    t.to_parquet(CACHE/(s+".turns.parquet"),index=False)
    ctl=matched(ts,t)
    ctl["control_ts"]=ts[ctl.row]
    ctl[["turn_id","control_ts"]].to_parquet(CACHE/(s+".controls.parquet"),index=False)
    t["turn_id"]=t.index
    t["size_class"]=pd.cut(t.leg_bp,[-np.inf,30,60,100,200,400,np.inf],right=False,labels=["<30","30-59","60-99","100-199","200-399","400+"]).astype("string")
    # Row pointers reconstruct all measured values at the five requested offsets.
    # Gaps remain missing; subtraction uses calendar hours.
    desc=t[["coin","turn_id","threshold","pivot_ts","confirmation_ts","direction","size_class"]].copy()
    for lag in (0,1,3,10,30):
        diff=desc.confirmation_ts-lag*HOUR
        desc[f"feature_ts_lag{lag}"]=diff.where(diff.isin(ts)).astype("Int64")
    # Prior-window bitmaps are stored once per observed bar, including controls.
    stems=list(f.columns)
    (CACHE/(s+".column_order.json")).write_text(json.dumps(stems),encoding="utf8")
    nbytes=(len(stems)+7)//8
    pos=np.zeros((len(f),nbytes),dtype=np.uint8)
    neg=pos.copy()
    known=pos.copy()
    summary=[]
    ci=np.searchsorted(ts,t.confirmation_ts)
    pi=np.searchsorted(ts,t.pivot_ts)
    id_groups={str(cls):g.index.values for cls,g in t.dropna(subset=["size_class"]).groupby("size_class",observed=True)}
    for offset in range(0,len(stems),32):
        names=stems[offset:offset+32]
        v=f[names]
        hist=v.rolling("30D",closed="left",min_periods=2)
        z=(v-hist.mean())/hist.std().replace(0,np.nan)
        z.loc[z.index<z.index[0]+pd.Timedelta(days=30)]=np.nan
        for array,obs in ((pos,z.ge(2)),(neg,z.le(-2)),(known,z.notna())):
            # Only earlier bars in the last 30 clock hours.
            active=obs.rolling("30h",closed="left",min_periods=1).max().fillna(0).to_numpy(dtype=bool)
            packed=np.packbits(active,axis=1,bitorder="little")
            array[:,offset//8:offset//8+packed.shape[1]]=packed
        for cls,idx in id_groups.items():
            controls=ctl.loc[ctl.turn_id.isin(idx),"row"].to_numpy()
            masks=[ci[idx],pi[idx],controls]
            for j,name in enumerate(names):
                byte=(offset+j)//8
                bit=1<<((offset+j)%8)
                ab=((pos[:,byte]|neg[:,byte])&bit)!=0
                ok=(known[:,byte]&bit)!=0
                vals=[]
                for nums in masks:
                    vals.extend((int(ab[nums].sum()),int(ok[nums].sum())))
                summary.append((s,cls,name,*vals))
    for label,arr in (("positive",pos),("negative",neg),("observed",known)):
        desc["pre_confirmation_"+label]=[bytes(row) for row in arr[ci]]
        desc["pre_pivot_"+label]=[bytes(row) for row in arr[pi]]
    desc.to_parquet(CACHE/(s+".explainer.parquet"),index=False)
    pd.DataFrame(summary,columns="coin size_class feature abnormal_confirmation known_confirmation abnormal_pivot known_pivot abnormal_control known_control".split()).to_parquet(CACHE/(s+".frequency.parquet"),index=False)
    print("turns",s,len(t),"control",len(ctl),flush=True)
def write_notes():
    import pyarrow.parquet as pq
    import pyarrow as pa
    for suffix,target in [("turns","TURNS_A5_1H"),("explainer","REVERSAL_EXPLAINER_1H")]:
        files=sorted(CACHE.glob("*."+suffix+".parquet"))
        if not files: continue
        out=ROOT/(target+".parquet")
        tmp=out.with_suffix(".tmp")
        with pq.ParquetWriter(tmp,pq.read_schema(files[0])) as writer:
            for p in files:
                for batch in pq.ParquetFile(p).iter_batches(batch_size=16384): writer.write_batch(batch)
        os.replace(tmp,out)
    stats=[]
    for p in sorted(CACHE.glob("*.turns.parquet")):
        v=pd.read_parquet(p)
        v["year"]=utc(v.pivot_ts).dt.year
        v["hour"]=utc(v.pivot_ts).dt.hour
        b=pd.read_parquet(CACHE/(p.name.split(".")[0]+".native.parquet"),columns=["close"])
        for (s,y,h),g in v.groupby(["coin","year","threshold"]):
            days=b.index[b.index.year==y].normalize().nunique()
            stats.append(dict(coin=s,year=y,threshold=h,n=len(g),observed_days=days,turns_per_day=len(g)/days,leg_p10=g.leg_bp.quantile(.1),leg_median=g.leg_bp.median(),leg_p90=g.leg_bp.quantile(.9),duration_p10=g.leg_hours.quantile(.1),duration_median=g.leg_hours.median(),duration_p90=g.leg_hours.quantile(.9),pullback_median=g.deepest_pullback_bp.median(),hour_counts=json.dumps(g.hour.value_counts().sort_index().to_dict())))
    st=pd.DataFrame(stats)
    if st.empty: return
    st.to_csv(ROOT/"TURN_STATS_A5_1H.csv",index=False)
    vals=pd.concat([pd.read_parquet(p,columns=["coin","threshold","leg_bp","leg_hours","deepest_pullback_bp"]) for p in CACHE.glob("*.turns.parquet")])
    lines=["# Hourly market notes",f"{vals.coin.nunique()} coins, {len(vals):,} confirmed turns counted across nine overlapping definitions. Each threshold describes a separate set of paths. Close-to-close ZigZag avoids assuming which intrabar extreme came first. The last leg of each uninterrupted segment is censored.",""]
    for h,g in vals.groupby("threshold"):
        lines.append(f"- {h}: {len(g):,} turns. Median completed leg {g.leg_bp.median():.1f} bp over {g.leg_hours.median():.1f} hours. Median deepest pullback {g.deepest_pullback_bp.median():.1f} bp.")
    lines+=["","The accompanying CSV breaks out counts per observed trading day, size and duration percentiles, pullbacks and the 24-hour UTC histogram for each coin/year. Binance USD-M is a proxy for BYDFi. Today's roster excludes delisted pairs.","ALERT: Descriptive turns overlap across thresholds. Only every-bar forward tests can establish economics."]
    (ROOT/"MARKET_NOTES_A5_1H.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    fs=pd.concat([pd.read_parquet(p) for p in CACHE.glob("*.frequency.parquet")])
    a=fs[(fs.size_class=="400+")].groupby("feature").sum(numeric_only=True)
    for k in ("pivot","confirmation","control"):
        a[k]=a["abnormal_"+k]/a["known_"+k].replace(0,np.nan)
    a["diff"]=a.pivot if False else a["pivot"]-a.control
    top=a.dropna(subset=["diff"]).sort_values("diff",ascending=False).head(8)
    lines=["# What preceded hourly turns","A factor is abnormal when it crosses two historical standard deviations. Rates below use observations with measured exposure. Ordinary controls match coin and calendar month of confirmation. Multiple thresholds can describe the same reversal. These comparisons describe associations.",""]
    for c,r in top.iterrows():
        lines.append(f"- {c}: ≥400 bp completed legs, {int(r.abnormal_pivot)}/{int(r.known_pivot)} before the price extreme, {int(r.abnormal_confirmation)}/{int(r.known_confirmation)} before confirmation, {int(r.abnormal_control)}/{int(r.known_control)} in controls.")
    lines+=["","The Parquet includes signed abnormal-factor bitmaps for each turn. Decode little-endian bit positions using cache/<coin>.column_order.json. All five fingerprint offsets reference cache/<coin>.features.parquet. Individual control timestamps are in the matching controls file.","ALERT: Pre-confirmation features may describe the bounce. Use the separate pre-pivot rates when asking what preceded the turn."]
    (ROOT/"REVERSAL_EXPLAINER_A5_1H.md").write_text("\n".join(lines)+"\n",encoding="utf8")
if __name__=="__main__":
    describe(sys.argv[1])
    write_notes()