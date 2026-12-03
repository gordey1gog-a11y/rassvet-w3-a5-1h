"""Build reusable hourly and five-minute sufficient statistics from sealed minute bars."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import panel
from hourly import SEAL
H=3600000
def minute_stats(b):
    c=b.close.astype(float);qty=b.volume.astype(float);q=b.quote_volume.astype(float)
    usd_price=q.div(qty.replace(0,np.nan))
    # Keep raw rolling sums so local code can verify both numerator and denominator.
    tv=qty.rolling(60,min_periods=60).sum()
    tq=q.rolling(60,min_periods=60).sum();mid=tq/tv.replace(0,np.nan)
    var=(qty*usd_price**2).rolling(60).sum()/tv.replace(0,np.nan)-mid**2
    tick=10.**(np.floor(np.log10(c.where(c>0)))-2)
    mins=b.index.hour*60+b.index.minute
    sess=b.index.floor("8h")
    anchor=b.open.where(mins%480==0).groupby(sess).ffill()
    ny=b.index.tz_convert("America/New_York")
    nt=ny.hour*60+ny.minute
    day=b.index.floor("D")
    profile={}
    for d,frame in b.groupby(day):
        if len(frame)!=1440 or frame.volume.sum()<=0:continue
        p=(frame.high+frame.low+frame.close)/3
        if p.isna().any() or frame.volume.isna().any():continue
        if p.max()==p.min():poc=p.iloc[0]
        else:
            hist,edges=np.histogram(p,bins=32,weights=frame.volume)
            j=int(hist.argmax());poc=(edges[j]+edges[j+1])*.5
        profile[d+pd.Timedelta(days=1)]=poc
    prev=pd.Series(day.map(profile),index=b.index,dtype=float)
    a=pd.DataFrame(index=b.index)
    a["AMIHUD"]=c.pct_change(fill_method=None).abs().div(q.replace(0,np.nan)).rolling(60).mean()
    a["STRUCT_ROUND"]=(c-(c/tick).round()*tick)/c*10000
    a["STRUCT_SESSION"]=(c/anchor-1)*10000
    a["TIME_MACRO_WINDOW"]=((ny.weekday<5)&(((nt>=510)&(nt<=539))|((nt>=600)&(nt<=629))|((nt>=840)&(nt<=869)))).astype(float)
    a["TIME_SESSION"]=mins//480
    a["TIME_TO_FUNDING"]=(480-mins%480)-(b.index.second+b.index.microsecond/1.e6)/60.
    a["VOLUME_PROFILE"]=(c-prev)/prev.replace(0,np.nan)
    a["VWAP_BANDS"]=((c-mid)/np.sqrt(var.clip(lower=0))).where(var>32*np.finfo(float).eps*mid**2)
    a["A5_LAST_MIN_RET"]=c.pct_change(fill_method=None)
    return a.loc[b.index.minute==59]
def main():
    parser=argparse.ArgumentParser();parser.add_argument("symbol")
    s=parser.parse_args().symbol
    root=Path("compact");root.mkdir(exist_ok=True)
    full=[];five=[];carry=pd.DataFrame();proof=[]
    cols=["open","high","low","close","volume","quote_volume","taker_buy_volume","taker_buy_quote"]
    targets=json.loads(Path("audit/RAW_PREFIX_BASE.json").read_text())
    target_times=sorted({int(t["cutoff_ms"]) for t in targets})
    for p,n in panel.prior(s):
        minute=panel.load_minutes(p,n,cols)
        for month,frame in minute.groupby(minute.index.tz_localize(None).to_period("M")):
            joined=pd.concat([carry,frame])
            if joined.index.has_duplicates:raise ValueError("Duplicate minute")
            tt=panel.millis(joined.index)
            seg=pd.Series(np.r_[True,np.diff(tt)!=60000],index=joined.index).cumsum()
            a=pd.concat([minute_stats(g) for _,g in joined.groupby(seg)])
            a=a.loc[a.index>=frame.index[0]]
            ts=panel.millis(frame.index)
            g=frame.groupby((ts//H+1)*H-1)
            raw=g.agg(open=("open","first"),high=("high","max"),low=("low","min"),close=("close","last"),n=("close","size"))
            net=2*frame.taker_buy_quote-frame.quote_volume
            for kind,vals in (("absflow",net.abs()),("volume",frame.quote_volume)):
                idx=vals.groupby((ts//H+1)*H-1).idxmax()
                raw["A5_PEAK_"+kind+"_SIDE"]=np.sign(net.reindex(idx.to_numpy()).to_numpy())
            raw["A5_MINUTES_OBSERVED"]=raw.n
            raw=raw[raw.n.eq(60)].copy();raw.index=pd.to_datetime(raw.index,unit="ms",utc=True)
            a=raw.join(a)
            for cut in target_times:
                instant=pd.Timestamp(cut,unit="ms",tz="UTC")
                if not(frame.index.min()<=instant<=frame.index.max()):continue
                prefix=frame.loc[frame.index<=instant]
                for lag in (0,1,3,10,30):
                    target=instant-pd.Timedelta(hours=lag)
                    source=joined.loc[(joined.index>target-pd.Timedelta(hours=1))&(joined.index<=target)]
                    known=len(source)==60 and len(prefix)>0
                    proof.append(dict(coin=s,cutoff_ms=cut,lag=lag,n=len(source),close=source.close.iloc[-1] if known else np.nan,last_minute_ret=(source.close.iloc[-1]/source.close.iloc[-2]-1) if known else np.nan))
            group=frame.groupby((ts//300000+1)*300000)
            small=group.agg(close=("close","last"),volume=("volume","sum"),taker_buy_volume=("taker_buy_volume","sum"),n=("close","size"))
            small=small.loc[small.n.eq(5)&(small.index<=SEAL)].drop(columns="n")
            five.append(small);full.append(a)
            carry=joined.tail(2880).copy()
    f=pd.concat(full);t=pd.concat(five)
    assert panel.millis(f.index).max()<=SEAL and t.index.max()<=SEAL and f.index.is_unique and t.index.is_unique
    f.to_parquet(root/(s+".hour.parquet"),compression="zstd")
    t.to_parquet(root/(s+".five.parquet"),compression="zstd")
    pd.DataFrame(proof,columns="coin cutoff_ms lag n close last_minute_ret".split()).to_parquet(root/(s+".raw_context.parquet"),index=False)
    (root/(s+".json")).write_text(json.dumps({"coin":s,"hours":len(f),"five_minutes":len(t),"target_rows":len(proof),"last_hour_ms":int(panel.millis(f.index)[-1])}))
if __name__=="__main__":main()
