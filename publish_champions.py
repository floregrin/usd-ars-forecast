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
    before=json.loads(json.dumps(config["horizons"]))
    out=Path("snapshot/approved_champions.json")
    old=json.loads(out.read_text()) if out.exists() else {"horizons":{}}
    state=live.load(config,issued)
    live.nominate(state,config,issued)
    digest=hashlib.sha256(q.to_csv(index=False).encode()).hexdigest()
    result={"issued_at":issued.isoformat(),"quote_at":quote.isoformat(),"base_price":float(p.iloc[-1]),"horizons":{},"history":[{"time":t.isoformat(),"close":float(v)} for t,v in daily.tail(365).items()]}
    for h,offset in HORIZONS.items():
        spec=config["horizons"][h]
        version=live.version(spec)
        prior=old["horizons"].get(h,{})
        previous=before[h] if before[h]!=spec else prior.get("previous_config",prior.get("config",spec))
        if prior.get("config",spec)!=spec:
            previous=prior["config"]
        def predict(t,base,target):
            return live.predict(spec,pairs,t,base,target)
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
            base=float(p.loc[t])
            prev=y if previous==spec else live.predict(previous,pairs,t,base,due)
            if y is not None and prev is not None:
                scored.append({"origin":t.isoformat(),"target":due.isoformat(),"actual_at":end.isoformat(),"actual":actual,"prediction":y,"current_champion":y,"previous_champion":prev,"no_change":base})
        metrics={k:sum(abs(x["actual"]-x[k]) for x in scored)/len(scored) if scored else None for k in ("current_champion","previous_champion","no_change")}
        result["horizons"][h]={"version":version,"config":spec,"previous_config":previous,"previous_version":live.version(previous),"target":target.isoformat(),"prediction":pred,"mae":metrics["current_champion"],"metrics":metrics,"n":len(scored),"backtest":scored}
    out=Path("snapshot/approved_champions.json")
    result["data_sha256"]=digest
    # Canonical CSV exports: never label an arbitrary champion as raw XGB.
    forecasts=[]; metrics_rows=[]; backtests=[]
    for h,row in result["horizons"].items():
        common={"horizon":h,"issued_at":result["issued_at"],"quote_at":result["quote_at"],"data_sha256":digest,"version":row["version"]}
        forecasts.append({**common,"target_at":row["target"],"base_price":result["base_price"],"champion_prediction":row["prediction"]})
        metrics_rows.append({**common,"n":row["n"],**{k+"_MAE":v for k,v in row["metrics"].items()}})
        backtests.extend({**common,**x} for x in row["backtest"])
    for name,rows in [("champion_forecast.csv",forecasts),("champion_metrics.csv",metrics_rows),("champion_backtest.csv",backtests)]:
        pd.DataFrame(rows).to_csv(out.parent/name,index=False)
    out.write_text(json.dumps(result,allow_nan=False,indent=2))
    live.PATH.write_text(json.dumps(state,allow_nan=False,indent=2))
    live.REG.write_text(json.dumps(config,allow_nan=False,indent=2))
if __name__=="__main__":main()
