"""Versioned forecasting methods; unknown methods fail closed."""
import math
import importlib.util
import hashlib
from pathlib import Path
import re
import numpy as np
import pandas as pd
from fx_model import fit_model, forecast, DAY

def predict(s,pairs,t,base,target):
    method=s.get("method","xgboost_blend")
    if method=="agent_plugin":
        return agent_predict(s,pairs,t,base,target)
    if method=="plugin":
        return plugin_predict(s,pairs,t,base,target)
    if method=="random_walk":
        return float(base)
    if method=="xgboost_blend" and s["xgb_weight"]==0:
        return float(base)
    train=pairs[(pairs.start>=t-pd.DateOffset(months=int(s["months"])))&(pairs.end<=t)]
    if len(train)<40:
        return None
    if method=="xgboost_blend":
        value=forecast(fit_model(train,s["params"]),base,t,target,s["xgb_weight"])[1]
    elif method=="median_log_drift":
        daily=train.loc[train.h=="1D","y"]
        if len(daily)<30:
            return None
        value=base*np.exp(float(daily.median())*float((target-t)/DAY))
    else:
        raise ValueError("Unsupported forecasting method: "+str(method))
    return float(value) if math.isfinite(value) and value>0 else None

def plugin_predict(s,pairs,t,base,target):
    """Execute a version-pinned, reviewed repository module, not arbitrary paths."""
    digest=s["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}",digest):
        raise ValueError("Invalid plugin digest")
    path=Path(__file__).resolve().parent/"research"/"models"/(digest+".py")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("Plugin content mismatch")
    spec=importlib.util.spec_from_file_location("fx_plugin_"+digest,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module,"API_VERSION",None)!=1 or not callable(getattr(module,"predict",None)):
        raise ValueError("Unsupported plugin interface")
    train=pairs.loc[pairs.end<=t].copy()
    value=module.predict(train,t,float(base),target,s.get("params",{}))
    if value is None:return None
    value=float(value)
    return value if math.isfinite(value) and value>0 else None

def agent_predict(s,pairs,t,base,target):
    import json, subprocess, tempfile, os
    from fx_model import TZ,HORIZONS
    digest=s["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}",digest):raise ValueError("Invalid digest")
    path=Path(__file__).resolve().parent/"research"/"models"/(digest+".py")
    code=path.read_bytes()
    if hashlib.sha256(code).hexdigest()!=digest:raise ValueError("Digest mismatch")
    a=pairs.loc[(pairs.h=="adjacent")&(pairs.end<=t)].sort_values("end")
    if a.empty or a.end.iloc[-1]!=t:return None
    prices=pd.Series(float(base)*np.exp(-a.y.iloc[::-1].cumsum().iloc[::-1].to_numpy()),index=pd.DatetimeIndex(a.start))
    prices=pd.concat([prices,pd.Series([base],index=[t])])
    daily=prices.groupby(prices.index.tz_convert(TZ).normalize()).tail(1)
    case={"dates":[str(x) for x in daily.index],"prices":daily.tolist(),"base":float(base),"target":str(target),"horizon":s["horizon"]}
    with tempfile.TemporaryDirectory() as tmp:
        os.chmod(tmp,0o755)
        Path(tmp,"candidate.py").write_bytes(code)
        Path(tmp,"case.json").write_text(json.dumps(case))
        cmd=["docker","run","--rm","--network=none","--read-only","--cap-drop=ALL","--security-opt=no-new-privileges","--pids-limit=64","--memory=512m","--cpus=1","--user=65534:65534","--tmpfs","/tmp:size=32m","-v",tmp+":/input:ro","python:3.11-slim","python","-I","-B","-c","import json,sys;sys.path.insert(0,'/input');from candidate import predict;print(json.dumps(float(predict(json.load(open('/input/case.json'))))))"]
        value=float(json.loads(subprocess.run(cmd,capture_output=True,text=True,timeout=40,check=True).stdout))
    return value if math.isfinite(value) and 0<value<1e7 else None
