"""Versioned forecasting methods; unknown methods fail closed."""
import math
import numpy as np
import pandas as pd
from fx_model import fit_model, forecast, DAY

def predict(s,pairs,t,base,target):
    method=s.get("method","xgboost_blend")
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
