"""Rebuild one quarantined GARCH column from hourly closes using fixed-order scalar QML."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import panel

N = 128
NAME = "F_1h__GARCH__n128_scalar_utc_month_qml"
HOUR = 3600000

def fit(window):
    # The normalized variance target is in squared returns. Use a scalar summation order for every fit.
    avg = math.fsum(window) / N
    var = max(math.fsum((v-avg)**2 for v in window)/N, 1.e-16)
    squares = tuple(v*v/var for v in window)
    def score(p):
        a,b = map(float,p)
        w = 1.-a-b
        if w <= 0:
            return 1.e9+abs(w)
        h = 1.
        acc = []
        for r2 in squares:
            acc.append(math.log(max(h,1.e-16))+r2/max(h,1.e-16))
            h = w+a*r2+b*h
        return math.fsum(acc)/N
    res = minimize(score,(.07,.88),method="SLSQP",bounds=((.0001,.98),(.0001,.98)),
                   constraints=[{"type":"ineq","fun":lambda ab:.999-ab[0]-ab[1]}],
                   options={"ftol":1.e-9,"maxiter":100})
    a,b = map(float,res.x) if res.success else (.07,.88)
    w = (1.-a-b)*var
    h = var
    for v in window:
        h = w+a*v*v+b*h
    return (w,a,b,h,bool(res.success))

def calc(close):
    idx=close.index
    stamps=panel.millis(idx)
    assert len(idx)==0 or stamps.max()<=panel.SEAL
    month=idx.year*12+idx.month
    c=close.to_numpy(dtype=float)
    out=np.full(len(c),np.nan)
    start=0
    fits=[]
    rets=[]
    for i,px in enumerate(c):
        if i==0 or stamps[i]-stamps[i-1]!=HOUR:
            start=i
            rets=[]
            continue
        rets.append(math.log(float(px)/float(c[i-1])))
        if i-start<N:
            continue
        if i-start==N or month[i]!=month[i-1]:
            window=rets[-N:]
            w,a,b,h,ok=fit(window)
            fits.append((int(stamps[i]),ok,w,a,b,hashlib.sha256(np.asarray(c[i-N:i+1],dtype="<f8").tobytes()).hexdigest()))
        else:
            h=w+a*rets[-1]**2+b*h
        out[i]=math.sqrt(max(h,0.))
    return pd.Series(out,index=idx,name=NAME,dtype="float32"),fits

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("symbol")
    s=parser.parse_args().symbol
    root=Path("reference")
    native=pd.read_parquet(next(root.rglob(s+".native.parquet")),columns=["close"])
    expected,fits=calc(native.close)
    p=Path("repair")
    p.mkdir(exist_ok=True)
    expected.to_frame().to_parquet(p/(s+".garch.parquet"))
    trials=json.loads(next(Path("validation").rglob(s+".prefix.json")).read_text())
    cuts=[row["cutoff_ms"] for row in trials]
    collector={cut:[] for cut in cuts}
    for path,n in panel.prior(s):
        minute=panel.load_minutes(path,n,["close"])
        for cut in cuts:
            limit=pd.Timestamp(cut,unit="ms",tz="UTC")
            before=minute.loc[minute.index<=limit]
            if before.empty:
                continue
            grouped=before.close.groupby((panel.millis(before.index)//HOUR+1)*HOUR-1)
            actual=grouped.last().loc[grouped.size().eq(60)]
            actual.index=pd.to_datetime(actual.index,unit="ms",utc=True)
            collector[cut].append(actual)
    result=[]
    for cut in cuts:
        ts=pd.Timestamp(cut,unit="ms",tz="UTC")
        raw=pd.concat(collector[cut]).sort_index()
        pref=expected.loc[:ts]
        same_prices=native.close.loc[:ts].equals(raw.rename("close"))
        replay,replay_fits=calc(raw)
        fit_ref=[row for row in fits if row[0]<=cut]
        same=bool(np.array_equal(pref.to_numpy(),replay.to_numpy(),equal_nan=True))
        result.append(dict(coin=s,cutoff_ms=cut,field=NAME,whole_prefix_rows=len(pref),raw_closes_match=same_prices,
                           fits_match=fit_ref==replay_fits,all_prefix_forecasts_match=same,non_null_points=int(replay.notna().sum()),
                           last_full=None if pd.isna(pref.iloc[-1]) else float(pref.iloc[-1]),
                           last_replay=None if pd.isna(replay.iloc[-1]) else float(replay.iloc[-1])))
    (p/(s+".repair.json")).write_text(json.dumps(result))
    if not all(row["raw_closes_match"] and row["all_prefix_forecasts_match"] and row["fits_match"] for row in result):
        raise ValueError(result)
if __name__=="__main__":
    main()
