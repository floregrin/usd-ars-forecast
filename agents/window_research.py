"""Compare training windows with fixed production model settings."""
import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from fx_model import HORIZONS, make_pairs, fit_model, forecast, load_config, match

WINDOWS = (3, 7, 12, 24, 48)

def run(db_path="usd_ars.sqlite"):
    with sqlite3.connect(db_path) as db:
        q = pd.read_sql_query("SELECT bar_end, close FROM prices ORDER BY bar_end", db)
    prices = pd.Series(q.close.to_numpy(), index=pd.to_datetime(q.bar_end, unit="s", utc=True))
    # Retain actual quote timestamps; use one last quote per completed UTC day.
    prices = prices[prices.index < pd.Timestamp.now(tz="UTC").normalize()]
    prices = prices.groupby(prices.index.normalize()).tail(1)
    pairs = make_pairs(prices)
    specs, config_id = load_config()
    results = []
    for h, offset in HORIZONS.items():
        spec = specs[h]
        rows = []
        # Weekly sampling limits compute; identical issue dates across windows.
        for t in prices.index[::5]:
            if t < prices.index[0]+pd.DateOffset(months=12):
                continue
            target = t+offset
            actual_at, actual = match(prices, target)
            if pd.isna(actual_at):
                continue
            base = float(prices.loc[t])
            row = {"issue": str(t), "actual_at": str(actual_at), "baseline": abs(actual-base)}
            for months in WINDOWS:
                train = pairs[(pairs.start>=t-pd.DateOffset(months=months)) & (pairs.end<=t)]
                # Shared elapsed-time model can extrapolate, but record whether
                # this horizon has any matured labels in the training window.
                n = int((train.h==h).sum())
                row[f"n_{months}"] = n
                if len(train)<40 or n<10:
                    continue
                model = fit_model(train, spec["params"])
                _, blend = forecast(model, base, t, target, spec["xgb_weight"])
                row[str(months)] = abs(actual-blend)
            rows.append(row)
        d = pd.DataFrame(rows)
        if d.empty or "48" not in d:
            results.append({"horizon":h,"status":"insufficient reference data"})
            continue
        split = pd.Timestamp(d.iloc[int(len(d)*.7)].issue)
        # Purge selection outcomes that mature after the holdout starts.
        sel = d[pd.to_datetime(d.actual_at)<split]
        test = d[pd.to_datetime(d.issue)>=split]
        comparisons = []
        for months in WINDOWS:
            key = str(months)
            if key not in d:
                comparisons.append({"months":months,"status":"insufficient matured horizon labels"})
                continue
            a = sel.dropna(subset=[key,"48"])
            b = test.dropna(subset=[key,"48"])
            if min(len(a),len(b))<5:
                comparisons.append({"months":months,"status":"insufficient matched samples"})
                continue
            comparisons.append({"months":months,"selection_mae":float(a[key].mean()),
                "selection_reference_mae":float(a["48"].mean()),"selection_n":len(a),
                "holdout_mae":float(b[key].mean()),"holdout_reference_mae":float(b["48"].mean()),
                "holdout_baseline_mae":float(b.baseline.mean()),"holdout_n":len(b)})
        eligible = [str(m) for m in WINDOWS if str(m) in d and len(sel.dropna(subset=[str(m),"48"]))>=5]
        common = sel.dropna(subset=eligible) if eligible else sel.iloc[:0]
        winner = min(eligible,key=lambda k:common[k].mean()) if len(common)>=5 else None
        final = test.dropna(subset=eligible) if eligible else test.iloc[:0]
        results.append({"horizon":h,"selected_months":int(winner) if winner else None,
            "common_selection_n":len(common),"common_holdout_n":len(final),
            "common_holdout_mae":{k:float(final[k].mean()) for k in eligible} if len(final)>=5 else {},
            "comparisons":comparisons,"forecasts":rows})
    path = Path("research/window_report.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"config_id":config_id,"method":"daily proxy; fixed current parameters; exploratory retrospective; 48 months maximum available history; no promotion","results":results},indent=2,allow_nan=False))

if __name__ == "__main__":
    run()
