from pathlib import Path
import json
import pandas as pd
import pyarrow.parquet as pq
def combine(files,path):
    writer=None
    n=0
    try:
        for p in files:
            meta=pq.ParquetFile(p)
            for batch in meta.iter_batches(batch_size=16384):
                if not writer:writer=pq.ParquetWriter(path,batch.schema,compression="zstd")
                writer.write_batch(batch);n+=len(batch)
    finally:
        if writer:writer.close()
    return n
def main():
    panels=Path("inputs");tables=Path("tables");tables.mkdir(exist_ok=True)
    data=Path("merged");data.mkdir(exist_ok=True)
    turns=sorted(panels.glob("description-*/panels/*.turns.parquet"))
    exp=sorted(panels.glob("description-*/panels/*.explainer.parquet"))
    roll=sorted(panels.glob("panel-*/*.roll.csv"))
    assert len(turns)==len(exp)==len(roll)==25
    n=combine(turns,data/"TURNS_A5_1H.parquet")
    m=combine(exp,data/"REVERSAL_EXPLAINER_1H.parquet")
    if n!=m:raise ValueError("Missing explanation")
    r=pd.concat([pd.read_csv(p) for p in roll],ignore_index=True)
    if r.duplicated(["coin","year","family"]).any():raise ValueError("Duplicate roll-call key")
    r.to_csv(tables/"ROLLCALL_A5_1H.csv",index=False)
    r.groupby(["coin","status"]).size().unstack(fill_value=0).to_csv(tables/"ROLLCALL_MATRIX.csv")
    stats=pd.concat([pd.read_csv(p) for p in panels.glob("description-*/descriptive/TURN_STATS_A5_1H.csv")])
    stats.to_csv(tables/"TURN_STATS_A5_1H.csv",index=False)
    ref=pd.concat([pd.read_parquet(p,columns=["threshold","leg_bp","leg_hours","deepest_pullback_bp"]) for p in turns])
    lines=["# Hourly market notes",f"The 25 roster contracts yielded {n:,} confirmed turns across nine overlapping close-based definitions. The last leg of each contiguous segment is censored.",""]
    for k,g in ref.groupby("threshold"):
        lines.append(f"- {k}: {len(g):,} turns, median completed leg {g.leg_bp.median():.1f} bp, median duration {g.leg_hours.median():.1f} hours, median deepest pullback {g.deepest_pullback_bp.median():.1f} bp.")
    lines+=["","TURN_STATS_A5_1H.csv separates coins, years, reversal definitions, per-day rates, size/duration percentiles and UTC hour counts. Turn sizes include the pre-confirmation move. Binance USD-M is the historical proxy for BYDFi. The roster excludes delisted contracts."]
    (tables/"MARKET_NOTES_A5_1H.md").write_text("\n".join(lines)+"\n")
    raw=pd.concat([pd.read_parquet(p) for p in panels.glob("description-*/panels/*.frequency.parquet")])
    raw.to_parquet(data/"FINGERPRINT_FREQUENCIES.parquet",index=False,compression="zstd")
    lines=["# Pre-pivot and pre-confirmation frequencies","These base descriptions pool overlapping threshold definitions. Controls match the confirmation month. The richer local revision separately matches pivot months.",""]
    a=raw[raw.size_class=="400+"].groupby("feature").sum(numeric_only=True)
    a=a[(a.known_pivot>0)&(a.known_control>0)].copy()
    a["diff"]=a.abnormal_pivot/a.known_pivot-a.abnormal_control/a.known_control
    for c,v in a.sort_values("diff",ascending=False).head(10).iterrows():
        lines.append(f"- {c}: {int(v.abnormal_pivot):,}/{int(v.known_pivot):,} before the pivot, {int(v.abnormal_confirmation):,}/{int(v.known_confirmation):,} before confirmation, {int(v.abnormal_control):,}/{int(v.known_control):,} in controls.")
    (tables/"REVERSAL_EXPLAINER_A5_1H.md").write_text("\n".join(lines)+"\n")
    rows=[]
    for f in Path("checks").glob("validation-*/*.prefix.json"):
        rows+=json.loads(f.read_text())
    p=pd.DataFrame(rows)
    p.to_json(tables/"RAW_PREFIX_BASE.json",orient="records")
    snap={"symbols":r.coin.nunique(),"turns":n,"explainers":m,"roll_rows":len(r),"statuses":r.status.value_counts().to_dict(),"raw_prefix_rows":len(p),"prefix_feature_mismatches":int(p.features_mismatched.sum()),"prefix_native_mismatches":int(p.native_mismatched.sum())}
    (tables/"BASE_RECEIPT.json").write_text(json.dumps(snap,indent=2));print(snap)
if __name__=="__main__":main()

