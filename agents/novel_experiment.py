"""Declarative experiments: no generated executable code."""
import json, sqlite3, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from fx_model import HORIZONS,TZ,make_pairs,fit_model,forecast,load_config,match
ROOT=Path("research")
def run(spec):
    method=spec.get("method")
    if method not in {"median_drift","mean_drift","ewma_drift"}:raise ValueError("Unsupported method")
    months=int(spec["months"]); lookback=int(spec["lookback"]); weight=float(spec["weight"])
    if not 1<=months<=48 or not 2<=lookback<=365 or not 0<=weight<=1:raise ValueError("Invalid experiment bounds")
    with sqlite3.connect("usd_ars.sqlite") as db:
        q=pd.read_sql_query("SELECT bar_end,close FROM prices ORDER BY bar_end",db)
    p=pd.Series(q.close.to_numpy(),index=pd.to_datetime(q.bar_end,unit="s",utc=True))
    daily=p.groupby(p.index.tz_convert(TZ).normalize()).tail(1)
    pairs=make_pairs(p); configs,_=load_config()
    registry=ROOT/"champion_registry.json"
    prior=json.loads(registry.read_text()) if registry.exists() else {}
    out={"spec":spec,"as_of":str(p.index[-1]),"data_sha256":hashlib.sha256(q.to_csv(index=False).encode()).hexdigest(),"horizons":{},"method":"Matched retrospective comparison; not live approval"}
    for h,offset in HORIZONS.items():
        cfg=configs[h]; incumbent=prior.get("horizons",{}).get(h,{}).get("champion",{"months":48,"params":cfg["params"],"weight":cfg["xgb_weight"]})
        def predict(t,base,target):
            d=daily.loc[(daily.index<=t)&(daily.index>=t-pd.DateOffset(months=months))].tail(lookback+1)
            r=np.log(d).diff().dropna()
            if len(r)<2:return None
            drift={"median_drift":lambda:r.median(),"mean_drift":lambda:r.mean(),"ewma_drift":lambda:r.ewm(span=max(2,lookback//2)).mean().iloc[-1]}[method]()
            candidate=float(base*(1+weight*np.expm1(np.clip(drift*(target-t).total_seconds()/86400,-3,3))))
            train=pairs[(pairs.start>=t-pd.DateOffset(months=incumbent["months"]))&(pairs.end<=t)]
            if incumbent["weight"]==0:reference=base
            elif len(train)<40:return None
            else:reference=forecast(fit_model(train,incumbent["params"]),base,t,target,incumbent["weight"])[1]
            return reference,candidate
        rows=[]
        for t in daily.index[::10]:
            if t<p.index[0]+pd.DateOffset(years=2):continue
            target=t.tz_convert(TZ)+offset; end,actual=match(p,target)
            if pd.isna(end):continue
            pred=predict(t,float(p.loc[t]),target)
            if pred:rows.append((abs(pred[0]-actual),abs(pred[1]-actual)))
        a=np.asarray(rows)
        out["horizons"][h]={"n":len(rows),"incumbent_mae":float(a[:,0].mean()) if len(rows) else None,"challenger_mae":float(a[:,1].mean()) if len(rows) else None,"incumbent":incumbent}
    (ROOT/"novel_latest.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    return out
