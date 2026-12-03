"""Recompute decision rows from physically truncated minute inputs."""
import argparse, json, os, shutil, zlib
from pathlib import Path
import numpy as np
import pandas as pd
import panel
from hourly import SEAL
FAMILY8=["AMIHUD","STRUCT_ROUND","STRUCT_SESSION","TIME_MACRO_WINDOW","TIME_SESSION","TIME_TO_FUNDING","VOLUME_PROFILE","VWAP_BANDS"]
def loadmodules():
    cat=panel.verified_module("catalogue","https://raw.githubusercontent.com/777gordey/rassvet-study/9beb7b51089429019d4ddd9077d2d9e60305f571/study_features.py","21d1ac9e06d626763995fcea0fd09cbeb8b7958934867bddd831fbfa2f5f1de0")
    canonical=panel.verified_module("minute_factors","https://raw.githubusercontent.com/gordey1gog-a11y/rassvet-w3-a2-1m/main/factors.py","876e6e6f0bc93cf04f2d1315299d9ff659f620bd60fac3e4d52430ea6cea397e")
    return cat,canonical
def addon(sym,paths):
    records=[]
    for p,n in paths:
        f=panel.load_minutes(p,n,["open","high","low","close","volume","quote_volume","taker_buy_quote","mark_price"])
        f["signed_flow"]=2*f.taker_buy_quote-f.quote_volume
        g=f.groupby(f.index.floor("h"))
        peakf=g.signed_flow.transform(lambda v:v.abs().max())
        peakv=g.quote_volume.transform("max")
        hour=g.size().rename("minutes").to_frame()
        for flag,mask in [("flow",f.signed_flow.abs()==peakf),("volume",f.quote_volume==peakv)]:
            v=f.loc[mask,["signed_flow"]].copy()
            v["burst_ts"]=panel.millis(v.index)
            obs=v.groupby(v.index.floor("h")).first()
            hour["peak_"+flag+"_side"]=np.sign(obs.signed_flow)
            hour["peak_"+flag+"_ts"]=obs.burst_ts
        hour["last_min_close"]=g.close.last()
        for name,val in [("signed_flow",f.signed_flow),("volume",f.quote_volume)]:
            hour["first_min_"+name]=val.groupby(f.index.floor("h")).first()
        hour.index+=pd.Timedelta(hours=1)-pd.Timedelta(milliseconds=1)
        records.append(hour.loc[hour.minutes.eq(60)])
    return pd.concat(records).sort_index()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("symbol")
    parser.add_argument("--young",action="store_true")
    args=parser.parse_args()
    sym=args.symbol
    origprior=panel.prior
    cache={}
    def cached(s):
        if s not in cache:cache[s]=list(origprior(s))
        return cache[s]
    panel.prior=cached
    cat,canonical=loadmodules()
    ctx={s:panel.context(s.upper()+"USDT") for s in ("btc","eth")}
    out=Path("verification");out.mkdir(exist_ok=True)
    if args.young:
        panel.process(sym,None,cat,canonical,ctx)
        # Young assets supply transfers only; do not use them in fitting or optimization.
        root=Path("panels")
        addon(sym,cached(sym)).to_parquet(root/(sym+".burst.parquet"))
        return
    root=Path("reference")
    x=pd.read_parquet(next(root.rglob(sym+".features.parquet")))
    native=pd.read_parquet(next(root.rglob(sym+".native.parquet")))
    f=pd.read_parquet(next(root.rglob(sym+".funding.parquet")))
    physical=cached(sym)
    extra=addon(sym,physical)
    extra.to_parquet(out/(sym+".burst.parquet"))
    # Reconstruct the minute mark immediately preceding each supplied settlement, for a labelled valuation proxy.
    marks=[]
    for p,n in physical:
        v=panel.load_minutes(p,n,["mark_price"]).mark_price
        cut=f.index[(f.index>=v.index[0])&(f.index<=v.index[-1])]
        if len(cut):
            mk=v.reindex(cut,method="ffill",tolerance=pd.Timedelta(minutes=1))
            marks.append(mk.rename("last_closed_minute_mark"))
    if marks:pd.concat(marks).to_frame().to_parquet(out/(sym+".funding_mark.parquet"))
    rng=np.random.default_rng(20261203+zlib.crc32(sym.encode()))
    chosen=np.sort(rng.choice(len(x),size=2,replace=False))
    raw=panel.load_minutes
    records=[]
    for j in chosen:
        cutoff=x.index[j]
        def bounded(s):
            return [(p,n) for p,n in cached(s) if int(p.stem.split("_")[-1])<=cutoff.year]
        def truncated(p,n,cols):
            a=raw(p,n,cols)
            return a.loc[a.index<=cutoff]
        panel.prior=bounded
        panel.load_minutes=truncated
        panel.settlements=lambda s,first:f.loc[f.index<=cutoff].copy()
        sliced={k:v.loc[v.index<=cutoff] for k,v in ctx.items()}
        panel.process(sym,None,cat,canonical,sliced)
        candidate=pd.read_parquet(Path("panels")/(sym+".features.parquet")).loc[cutoff]
        rawbar=pd.read_parquet(Path("panels")/(sym+".native.parquet")).loc[cutoff]
        old=x.loc[cutoff]
        same=(candidate==old)|(candidate.isna()&old.isna())
        orig=native.loc[cutoff]
        c=list(set(rawbar.index)&set(orig.index))
        nmatch=(orig[c]==rawbar[c])|(orig[c].isna()&rawbar[c].isna())
        records.append(dict(coin=sym,cutoff_ms=int(cutoff.value//1000000),features_checked=len(same),features_mismatched=int((~same).sum()),native_checked=len(nmatch),native_mismatched=int((~nmatch).sum()),differing_features=list(same.index[~same]),differing_native=list(nmatch.index[~nmatch])))
        panel.prior=cached
        panel.load_minutes=raw
    (out/(sym+".prefix.json")).write_text(json.dumps(records))
    print("truncated raw results",sym,[(r["features_checked"],r["features_mismatched"],r["native_mismatched"]) for r in records],flush=True)
if __name__=="__main__":main()

