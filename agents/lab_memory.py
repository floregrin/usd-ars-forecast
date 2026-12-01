"""Append-only research records and bounded context."""
import json, hashlib, os
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path("research")
def compact(x, depth=0):
    if depth>8:return None
    if isinstance(x,dict):return {k:compact(v,depth+1) for k,v in list(x.items())[:40] if k not in {"rows","predictions","review","history","messages"}}
    if isinstance(x,list):return [compact(v,depth+1) for v in x[:12]]
    if isinstance(x,str):return x[:800]
    return x
def memory():
    p=ROOT/"lab_history.json"
    return json.loads(p.read_text()) if p.exists() else []
def context():
    return {"historical_topics":["XGBoost elapsed-time returns","random walk blends","3/7/12/24/48 month windows","Merval and country risk returns","momentum and volatility","matched retrospective champion comparisons"],"recent_runs": [compact(x) for x in memory()[-5:]]}
def save(record):
    ROOT.mkdir(exist_ok=True)
    p=ROOT/"lab_history.json"
    rows=memory()
    record["run_id"]=os.getenv("GITHUB_RUN_ID",datetime.now(timezone.utc).isoformat())
    if not any(x["run_id"]==record["run_id"] for x in rows):rows.append(record)
    p.write_text(json.dumps(rows,indent=2,allow_nan=False))
