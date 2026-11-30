"""Forward-only paired trials; no historical forecasts enter the ledger."""
import json, hashlib, sqlite3, math
from pathlib import Path
from urllib.request import urlopen
import pandas as pd
from fx_model import HORIZONS,TZ,WINDOW,fit_model,forecast
PATH=Path("snapshot/prospective.json")
REG=Path("approved_champions.json")
def version(s):
    return hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()[:16]
def predict(s,pairs,t,base,target):
    if s["xgb_weight"]==0:return base
    train=pairs[(pairs.start>=t-pd.DateOffset(months=s["months"]))&(pairs.end<=t)]
    if len(train)<40:return None
    return forecast(fit_model(train,s["params"]),base,t,target,s["xgb_weight"])[1]
def gate(rows):
    chosen=[];last=None
    for r in sorted(rows,key=lambda x:x["issued_at"]):
        if last is None or pd.Timestamp(r["issued_at"])>=last:
            chosen.append(r);last=pd.Timestamp(r["actual_at"])
    if len(chosen)<20:return {"n":len(chosen),"passed":False}
    a=[abs(r["actual"]-r["prediction"]) for r in chosen[:20]]
    b=[abs(r["actual"]-r["challenger"]) for r in chosen[:20]]
    gain=1-sum(b)/sum(a) if sum(a)>0 else 0
    wins=sum(y<x for x,y in zip(a,b))
    return {"n":20,"gain":gain,"wins":wins,"passed":gain>=.05 and wins>=15}
def load(config,now):
    state=json.loads(PATH.read_text()) if PATH.exists() else {"rows":[],"trials":{},"decisions":[]}
    with sqlite3.connect("usd_ars.sqlite") as db:
        for r in state["rows"]:
            target=pd.Timestamp(r["target"])
            if r["status"]!="pending" or now<target+WINDOW:continue
            q=db.execute("SELECT bar_end,close,first_seen FROM quotes WHERE bar_end>=? AND bar_end<=? AND first_seen>? AND first_seen<=? ORDER BY bar_end,first_seen,resolution LIMIT 1",(target.timestamp(),(target+WINDOW).timestamp(),pd.Timestamp(r["issued_at"]).timestamp(),now.timestamp())).fetchone()
            if q:r.update(status="scored",actual=float(q[1]),actual_at=pd.Timestamp(q[0],unit="s",tz="UTC").isoformat(),received_at=pd.Timestamp(q[2],unit="s",tz="UTC").isoformat())
            else:r["status"]="unmatched"
            r["scored_at"]=now.isoformat()
    for h,t in state["trials"].items():
        if t["status"]!="active":continue
        if version(config["horizons"][h])!=t["incumbent"]:
            t["status"]="superseded";continue
        g=gate([r for r in state["rows"] if r.get("trial_id")==t["id"] and r["status"]=="scored" and "challenger" in r])
        t["gate"]=g
        if g["n"]>=20:
            t["status"]="promoted" if g["passed"] else "rejected"
            state["decisions"].append({"horizon":h,"at":now.isoformat(),"trial":t.copy()})
            if g["passed"]:config["horizons"][h]=t["candidate"]
    return state
def nominate(state,config,now):
    try:
        with urlopen("https://raw.githubusercontent.com/floregrin/usd-ars-forecast/fx-agents-v1/research/champion_registry.json",timeout=10) as r:
            candidates=json.load(r)["horizons"]
    except Exception as e:
        print("No research nominations:",type(e).__name__);return
    for h,e in candidates.items():
        if h not in HORIZONS or state["trials"].get(h,{}).get("status")=="active":continue
        try:
            c=e["challenger"];p=c["params"]
            if set(p)-{"max_depth","n_estimators","learning_rate"}:continue
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in p.values()):continue
            if not 1<=p.get("max_depth",6)<=10 or not 1<=p.get("n_estimators",100)<=500 or not 0<p.get("learning_rate",.3)<=1:continue
            s={"months":int(c["months"]),"xgb_weight":float(c["weight"]),"params":p}
            if not 1<=s["months"]<=48 or not 0<=s["xgb_weight"]<=1:continue
            if e.get("holdout_n",0)<20 or (e.get("improvement_pct") or 0)<5:continue
            inc=version(config["horizons"][h])
            if version(s)==inc or any(d["horizon"]==h and d["trial"]["candidate"]==s and d["trial"]["incumbent"]==inc for d in state["decisions"]):continue
            state["trials"][h]={"id":h+version(s)+now.isoformat(),"candidate":s,"incumbent":inc,"status":"active","gate":{"n":0,"passed":False}}
        except (KeyError,TypeError,ValueError):continue
def issue(state,h,s,pairs,quote,base,now,target,pred,digest):
    if any(r["horizon"]==h and pd.Timestamp(r["issued_at"]).tz_convert(TZ).date()==now.tz_convert(TZ).date() for r in state["rows"]):return
    r={"horizon":h,"issued_at":now.isoformat(),"quote_at":quote.isoformat(),"target":target.isoformat(),"base":base,"prediction":pred,"version":version(s),"config":s,"data_sha256":digest,"status":"pending"}
    t=state["trials"].get(h,{})
    if t.get("status")=="active" and t["incumbent"]==version(s):
        b=predict(t["candidate"],pairs,quote,base,target)
        if b is not None:r.update(trial_id=t["id"],challenger=b,challenger_config=t["candidate"])
    state["rows"].append(r)
