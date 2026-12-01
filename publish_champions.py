"""Publish version-matched forecasts and retrospective diagnostics from approved configs."""
import hashlib,json,sqlite3
from pathlib import Path
import pandas as pd
import prospective as live
from fx_model import HORIZONS,TZ,make_pairs,fit_model,forecast,match
def main():
    config=json.loads(Path("approved_champions.json").read_text())
    assert config["schema"]==1 and set(config["horizons"])==set(HORIZONS)
    issued=pd.Timestamp.now(tz="UTC")
    with sqlite3.connect("usd_ars.sqlite") as db:
        q=pd.read_sql_query("SELECT bar_end,close FROM prices WHERE first_seen<=? AND bar_end<=? ORDER BY bar_end",db,params=(issued.timestamp(),issued.timestamp()))
    p=pd.Series(q.close.to_numpy(),index=pd.to_datetime(q.bar_end,unit="s",utc=True))
    assert len(p)>0 and (p>0).all()
    pairs=make_pairs(p)
    daily=p.groupby(p.index.tz_convert(TZ).normalize()).tail(1)
    quote=p.index[-1]
    if issued-quote>pd.Timedelta(days=4):raise RuntimeError("Stale quote archive")
    state=live.load(config,issued)
    live.nominate(state,config,issued)
    digest=hashlib.sha256(q.to_csv(index=False).encode()).hexdigest()
    result={"issued_at":issued.isoformat(),"quote_at":quote.isoformat(),"base_price":float(p.iloc[-1]),"horizons":{},"history":[{"time":t.isoformat(),"close":float(v)} for t,v in daily.tail(365).items()]}
    for h,offset in HORIZONS.items():
        spec=config["horizons"][h]; months=int(spec["months"]); weight=float(spec["xgb_weight"])
        assert 1<=months<=48 and 0<=weight<=1
        version=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
        def predict(t,base,target):
            if weight==0:return float(base)
            train=pairs[(pairs.start>=t-pd.DateOffset(months=months))&(pairs.end<=t)]
            if len(train)<40:return None
            return forecast(fit_model(train,spec["params"]),base,t,target,weight)[1]
        target=issued.tz_convert(TZ)+offset
        pred=predict(quote,float(p.iloc[-1]),target)
        if pred is None:raise RuntimeError("Insufficient training data: "+h)
        live.issue(state,h,spec,pairs,quote,float(p.iloc[-1]),issued,target,pred,digest)
        rows=[]
        for t in daily.index[::5]:
            due=t.tz_convert(TZ)+offset
            if due>quote:continue
            end,actual=match(p,due)
            if pd.isna(end):continue
            rows.append((t,due,end,actual))
        scored=[]
        for t,due,end,actual in rows[-24:]:
            y=predict(t,float(p.loc[t]),due)
            if y is not None:
                base=float(p.loc[t])
                row={"target":due.isoformat(),"actual":actual,"prediction":y,"no_change":base}
                if weight>0:
                    row["xgboost"]=base+(y-base)/weight
                scored.append(row)
        mae=sum(abs(x["actual"]-x["prediction"]) for x in scored)/len(scored) if scored else None
        result["horizons"][h]={"version":version,"config":spec,"target":target.isoformat(),"prediction":pred,"mae":mae,"n":len(scored),"backtest":scored}
    out=Path("snapshot/approved_champions.json")
    out.write_text(json.dumps(result,allow_nan=False,indent=2))
    live.PATH.write_text(json.dumps(state,allow_nan=False,indent=2))
    live.REG.write_text(json.dumps(config,allow_nan=False,indent=2))
if __name__=="__main__":main()
