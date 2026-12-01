"""Bounded hypothesis selection and chronological FX challenger evaluation."""
import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from fx_model import HORIZONS

def run(db_path="usd_ars.sqlite"):
    with sqlite3.connect(db_path) as db:
        q = pd.read_sql_query("SELECT bar_end, close FROM prices ORDER BY bar_end", db)
    s = pd.Series(q.close.to_numpy(), index=pd.to_datetime(q.bar_end, unit="s", utc=True))
    # Completed UTC days only; historical archive is not a vintage data feed.
    s = s.resample("1D").last().dropna()
    s = s[s.index < pd.Timestamp.now(tz="UTC").normalize()]
    r = np.log(s).diff()
    features = pd.DataFrame({"momentum": np.log(s/s.shift(5)), "volatility": r.rolling(20).std(), "drift": r.rolling(20).mean()})
    results = []
    for horizon, offset in HORIZONS.items():
        due = s.index + offset
        j = s.index.searchsorted(due)
        valid = j < len(s)
        i = np.flatnonzero(valid)
        j = j[valid]
        keep = s.index[j]-due[i] <= pd.Timedelta(days=2)
        i, j = i[keep], j[keep]
        d = features.iloc[i].copy()
        d["base"] = s.iloc[i].to_numpy()
        d["actual"] = s.iloc[j].to_numpy()
        d["end"] = s.index[j]
        d = d.dropna()
        if len(d)<100:
            results.append({"horizon": horizon, "status": "insufficient data"})
            continue
        cut = d.index[int(len(d)*.6)]
        hold = d.index[int(len(d)*.8)]
        candidates = {"momentum": ["momentum"], "volatility_regime": ["momentum","volatility","drift"]}
        def predict(cols, evaluation):
            out = []
            for t, row in evaluation.iterrows():
                train = d[(d["end"]<=t)&(d.index<t)]
                if len(train)<40:
                    out.append(np.nan)
                    continue
                m = XGBRegressor(n_estimators=40,max_depth=2,n_jobs=1,random_state=42)
                m.fit(train[cols], np.log(train.actual/train.base))
                out.append(row.base*np.exp(m.predict(row[cols].to_frame().T.astype(float))[0]))
            return np.array(out)
        selection = d[(d.index>=cut)&(d.index<hold)&(d["end"]<hold)].iloc[::5]
        test = d[d.index>=hold].iloc[::5]
        if len(selection)<5 or len(test)<5:
            results.append({"horizon":horizon,"status":"insufficient matured samples"})
            continue
        scores = {"random_walk": float(np.mean(abs(selection.actual-selection.base)))}
        for name, cols in candidates.items():
            pred = predict(cols, selection)
            if np.isfinite(pred).all():
                scores[name] = float(np.mean(abs(selection.actual-pred)))
        winner = min(scores,key=scores.get)
        pred = test.base.to_numpy() if winner=="random_walk" else predict(candidates[winner],test)
        if not np.isfinite(pred).all():
            results.append({"horizon":horizon,"status":"insufficient training"})
            continue
        mae = float(np.mean(abs(test.actual-pred)))
        baseline = float(np.mean(abs(test.actual-test.base)))
        results.append({"horizon":horizon,"selected":winner,"selection_mae":scores,"holdout_mae":mae,"baseline_mae":baseline,"n":len(test),"decision":"review" if mae<.95*baseline and winner!="random_walk" else "retain baseline"})
    path = Path("research/experiment_report.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"as_of":str(pd.Timestamp.now(tz="UTC")),"method":"daily proxy; overlapping targets; exploratory, no automatic promotion","results":results},indent=2,allow_nan=False))

if __name__ == "__main__":
    run()
