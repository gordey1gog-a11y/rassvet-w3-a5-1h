"""Read the public actual settlement history through the seal and reconcile archived rates."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from hourly import SEAL,session
from panel import millis
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("symbol")
    s=parser.parse_args().symbol
    p=Path("reference")
    native=pd.read_parquet(next(p.rglob(s+".native.parquet")),columns=["close"])
    archive=pd.read_parquet(next(p.rglob(s+".funding.parquet")))
    start=int(millis(native.index[:1])[0]-3600000+1)
    full=[];cursor=start
    fetch_complete=True;failure=None
    while cursor<=SEAL:
        url="https://fapi.binance.com/fapi/v1/fundingRate"
        resp=session.get(url,params={"symbol":s,"startTime":cursor,"endTime":SEAL,"limit":1000},timeout=30)
        if resp.status_code in (403,451):
            fetch_complete=False;failure="public funding endpoint returned "+str(resp.status_code)
            break
        resp.raise_for_status()
        batch=resp.json()
        if not isinstance(batch,list):raise ValueError("Invalid public funding response")
        if not batch:break
        assert all(q["symbol"]==s and cursor<=q["fundingTime"]<=SEAL for q in batch)
        full.extend(batch)
        cursor=max(q["fundingTime"] for q in batch)+1
        if len(batch)<1000:break
        time.sleep(.2)
    if not full:
        out=Path("young_settlements");out.mkdir(exist_ok=True)
        a=archive.copy()
        q=pd.DataFrame({"symbol":s,"ts":millis(a.index),"rate":a.funding_rate.to_numpy(),"mark":np.nan})
        q.to_csv(out/(s+".csv"),index=False)
        (out/(s+".json")).write_text(json.dumps({"symbol":s,"query_start":start,"end_requested":SEAL,"complete":False,"events":len(q),"missing_marks":len(q),"last":int(q.ts.max()) if len(q) else None,"reason":failure or "empty public result"}))
        return
    f=pd.DataFrame(full).rename(columns={"fundingTime":"ts","fundingRate":"rate","markPrice":"mark"})
    f["rate"]=pd.to_numeric(f.rate,errors="raise")
    f["mark"]=pd.to_numeric(f.get("mark"),errors="coerce")
    f["mark"]=f.mark.where(f.mark>0)
    if f.ts.duplicated().any():raise ValueError("Repeated settlement")
    f=f.set_index(pd.to_datetime(f.ts,unit="ms",utc=True)).sort_index()
    old=archive.loc[archive.index>=f.index.min(),"funding_rate"]
    common=old.index.intersection(f.index)
    if len(common) and not np.allclose(old.loc[common],f.loc[common,"rate"],rtol=0,atol=1.e-10):raise ValueError("Archive rates conflict")
    missing=old.index.difference(f.index)
    if len(missing):raise ValueError("Published rate missing from bounded list")
    result=Path("young_settlements");result.mkdir(exist_ok=True)
    f[["symbol","rate","mark","ts"]].to_csv(result/(s+".csv"),index=False)
    (result/(s+".json")).write_text(json.dumps({"symbol":s,"query_start":start,"complete":fetch_complete,"end_inclusive":SEAL,"events":len(f),"overlap_rows":len(common),"missing_marks":int(f.mark.isna().sum()),"first":int(f.ts.min()),"last":int(f.ts.max())}))
if __name__=="__main__":main()

