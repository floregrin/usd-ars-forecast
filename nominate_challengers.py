"""Compare versioned candidate specifications against the current production model."""
import hashlib,json,sqlite3
from pathlib import Path
import pandas as pd
from fx_model import HORIZONS,TZ,make_pairs,match
from model_engine import predict
def run():
    root=Path("research");root.mkdir(exist_ok=True)
    manifest=root/"candidate_models.json"
    candidates=json.loads(manifest.read_text()) if manifest.exists() else {}
    approved=json.loads(Path("approved_champions.json").read_text())["horizons"]
    with sqlite3.connect("usd_ars.sqlite") as db:
        q=pd.read_sql_query("SELECT bar_end,close FROM prices ORDER BY bar_end",db)
    p=pd.Series(q.close.to_numpy(),index=pd.to_datetime(q.bar_end,unit="s",utc=True))
    pairs=make_pairs(p)
    out={"as_of":str(p.index[-1]),"data_sha256":hashlib.sha256(q.to_csv(index=False).encode()).hexdigest(),"horizons":{}}
    origins=p.groupby(p.index.tz_convert(TZ).normalize()).tail(1).index[::5]
    for h,offset in HORIZONS.items():
        incumbent=approved[h]
        configs=[{"method":"random_walk"},*candidates.get(h,[])]
        if incumbent.get("method","xgboost_blend")=="xgboost_blend":
            for months in [3,7,12,24,48]:
                for weight in [0.,.25,.5,1.,incumbent["xgb_weight"]]:
                    configs.append({"months":months,"params":incumbent["params"],"xgb_weight":weight})
        rows=[]
        for t in origins:
            if t<p.index[0]+pd.DateOffset(years=1):continue
            target=t.tz_convert(TZ)+offset;end,actual=match(p,target)
            if pd.notna(end):rows.append((t,target,end,actual))
        entry={"champion":incumbent,"previous_champion":incumbent,"status":"retained","errors":[]}
        out["horizons"][h]=entry
        if len(rows)<25:continue
        split=rows[int(.65*len(rows))][0]
        sel=[r for r in rows if r[2]<split];test=[r for r in rows if r[0]>=split]
        if len(sel)<5 or len(test)<20:continue
        def score(s,rs):
            errors=[]
            for t,target,end,actual in rs:
                y=predict(s,pairs,t,float(p.loc[t]),target)
                if y is None:return None
                errors.append(abs(y-actual))
            return sum(errors)/len(errors)
        baseline=score(incumbent,sel)
        if baseline is None:continue
        ranked=[]
        for c in configs:
            try:
                a=score(c,sel)
                if a is not None:ranked.append((a,c))
            except Exception as exc:entry["errors"].append({"candidate":c,"error":str(exc)})
        if not ranked:continue
        a,c=min(ranked,key=lambda x:x[0])
        try:
            b=score(c,test);i=score(incumbent,test)
            if b is None or i is None or i<=0:continue
            gain=100*(1-b/i)
            entry.update(challenger=c,incumbent_mae=i,challenger_mae=b,improvement_pct=gain,selection_n=len(sel),holdout_n=len(test),status="nominated for prospective trial" if gain>=5 else "retained")
        except Exception as exc:entry["errors"].append({"candidate":c,"error":str(exc)})
    (root/"challenger_nominations.json").write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":run()
