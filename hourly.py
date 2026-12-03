"""Aggregate allowlisted Binance public archives, verifying published hashes before parsing."""
import argparse
import calendar
import hashlib
import io
import re
import tempfile
import zipfile
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SEAL = 1763164799999
FIXED = "BTC ETH SOL XRP TRX LINK ZEC BNB DOGE SUI 1000PEPE WLD ORDI 1000BONK WIF ENA".split()
COLS = ["t","open","high","low","close","volume","end","quote_volume","count","taker_buy_volume","taker_buy_quote_volume","ignore"]
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))

def permitted(period):
    return bool(re.fullmatch(r"\d{4}-\d{2}(-\d{2})?",period)) and (period < "2025-11" if len(period)==7 else period <= "2025-11-14")

def one_zip(stream):
    parts=[]
    with zipfile.ZipFile(stream) as z:
        names=z.namelist()
        if len(names)!=1:
            raise ValueError(names)
        with z.open(names[0]) as member:
            for a in pd.read_csv(member,names=COLS,chunksize=60000,header=None):
                a=a.loc[a.t.astype(str).str.fullmatch(r"\d+")].apply(pd.to_numeric)
                assert a.t.le(SEAL).all() and a.end.le(SEAL).all()
                if not a.t.is_monotonic_increasing or a.t.duplicated().any() or not (a.end-a.t).eq(59999).all():
                    raise ValueError("Invalid minute sequence")
                a["close_time"]=(a.t//3600000+1)*3600000-1
                a["flow"]=2*a.taker_buy_quote_volume-a.quote_volume
                a["burst_volume"]=a.quote_volume
                a["burst_absflow"]=a.flow.abs()
                agg={"open":"first","high":"max","low":"min","close":"last","volume":"sum","quote_volume":"sum","count":"sum","taker_buy_volume":"sum","taker_buy_quote_volume":"sum","burst_volume":"max","burst_absflow":"max","flow":"last","t":"count"}
                parts.append(a.groupby("close_time",sort=False).agg(agg))
    if not parts:
        return pd.DataFrame()
    agg["t"]="sum"
    out=pd.concat(parts).groupby(level=0,sort=True).agg(agg).rename(columns={"t":"minutes","flow":"last_min_flow"})
    return out

def remote(sym,period):
    assert permitted(period)
    kind="monthly" if len(period)==7 else "daily"
    name=f"{sym}-1m-{period}.zip"
    url=f"https://data.binance.vision/data/futures/um/{kind}/klines/{sym}/1m/{name}"
    check=session.get(url+".CHECKSUM",timeout=30)
    if check.status_code==404:
        return None
    check.raise_for_status()
    expected=check.text.split()[0].lower()
    digest=hashlib.sha256()
    with tempfile.TemporaryFile() as tmp, session.get(url,stream=True,timeout=60) as reply:
        reply.raise_for_status()
        for buf in reply.iter_content(262144):
            digest.update(buf)
            tmp.write(buf)
        if expected!=digest.hexdigest():
            raise ValueError(f"{name} hash mismatch")
        tmp.seek(0)
        return one_zip(tmp)

def factors(b):
    b=b.copy()
    close=b.close
    for lag in (1,3,10,30):
        b[f"ret_{lag}"]=close.pct_change(lag,fill_method=None)*10000
        b[f"flow_{lag}"]=(2*b.taker_buy_quote_volume-b.quote_volume).rolling(lag).sum()/b.quote_volume.rolling(lag).sum().replace(0,np.nan)
    prev=close.shift()
    b["atr14"]=pd.concat([b.high-b.low,(b.high-prev).abs(),(b.low-prev).abs()],axis=1).max(axis=1).rolling(14).mean()
    return b

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--symbols",required=True)
    p.add_argument("--shard",type=int,required=True)
    args=p.parse_args()
    target=Path("result")
    target.mkdir(exist_ok=True)
    periods=[str(m) for m in pd.period_range("2019-09","2025-10",freq="M")]+[f"2025-11-{d:02}" for d in range(1,15)]
    for sym in args.symbols.split(",")[args.shard::3]:
        assert re.fullmatch(r"[A-Z0-9]+USDT",sym)
        by_period=[]
        for period in periods:
            bars=remote(sym,period)
            if bars is not None and not bars.empty:
                by_period.append(bars)
        if not by_period:
            raise RuntimeError(f"No public archive for {sym}")
        raw=pd.concat(by_period).sort_index()
        if raw.index.duplicated().any():
            raise ValueError("Duplicate hour")
        # Keep partial hours for coverage. Reindex before rolling to preserve time gaps.
        filled=raw[raw.minutes.eq(60)].reindex(range(raw.index.min(),raw.index.max()+1,3600000))
        out=raw.join(factors(filled).drop(columns=list(raw)),how="left")
        out.index.name="close_time"
        out.to_parquet(target/f"{sym}.parquet")
        print(sym,len(out),int(out.index.max()),flush=True)
if __name__=="__main__":
    main()
