"""Read bounded public monthly candles plus the daily sealed suffix."""
import hashlib, re, tempfile, zipfile
from pathlib import Path
import pandas as pd
from hourly import COLS, SEAL, permitted, session

def monthly_source(sym,kind,period):
    assert re.fullmatch(r"[A-Z0-9]+USDT",sym) and permitted(period)
    group="daily" if len(period)>7 else "monthly"
    url=f"https://data.binance.vision/data/futures/um/{group}/{kind}/{sym}/1m/{sym}-1m-{period}.zip"
    check=session.get(url+".CHECKSUM",timeout=30)
    if check.status_code==404: return None
    check.raise_for_status()
    with tempfile.TemporaryFile() as tmp, session.get(url,stream=True,timeout=120) as r:
        r.raise_for_status()
        sha=hashlib.sha256()
        for buf in r.iter_content(2**19):
            sha.update(buf)
            tmp.write(buf)
        if sha.hexdigest()!=check.text.split()[0].lower(): raise ValueError(f"{kind} checksum mismatch")
        tmp.seek(0)
        pieces=[]
        with zipfile.ZipFile(tmp) as z, z.open(z.namelist()[0]) as m:
            for a in pd.read_csv(m,names=COLS,chunksize=60000):
                a=a.loc[a.end.astype(str).str.fullmatch(r"\d+")].apply(pd.to_numeric)
                assert a.end.max()<=SEAL
                if not (a.end-a.t).eq(59999).all(): raise ValueError("Invalid minute")
                a.index=pd.to_datetime(a.end+1,unit="ms",utc=True)
                if kind=="klines":
                    a=a[["open","high","low","close","volume","quote_volume","count","taker_buy_volume","taker_buy_quote_volume"]].rename(columns={"count":"trades","taker_buy_quote_volume":"taker_buy_quote"})
                else:
                    a=a[["close"]].rename(columns={"close":"mark_price" if kind=="markPriceKlines" else "index_price"})
                pieces.append(a)
        return pd.concat(pieces)
def build_years(sym,first):
    parts={}
    months=[str(t) for t in pd.period_range(first,"2025-10",freq="M")]+[f"2025-11-{d:02}" for d in range(1,15)]
    for period in months:
        a=monthly_source(sym,"klines",period)
        if a is None: continue
        for kind,c in [("markPriceKlines","mark_price"),("indexPriceKlines","index_price")]:
            p=monthly_source(sym,kind,period)
            a[c]=p[c].reindex(a.index) if p is not None else float("nan")
        parts.setdefault(period[:4],[]).append(a)
    for yr,frames in parts.items():
        b=pd.concat(frames)
        dest=Path(f"new_minutes_{sym}_{yr}.parquet")
        b.to_parquet(dest)
        yield dest,len(b)

