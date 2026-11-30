"""Matched retrospective comparisons against deployed blend; no automatic promotion."""
import json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from fx_model import HORIZONS, make_pairs, fit_model, forecast, load_config, match, TZ

def run():
    with sqlite3.connect("usd_ars.sqlite") as db:
        q=pd.read_sql_query("SELECT bar_end,close FROM prices ORDER BY bar_end",db)
    p=pd.Series(q.close.to_numpy(),index=pd.to_datetime(q.bar_end,unit="s",utc=True))
    pairs=make_pairs(p)
    specs,key=load_config()
    snapshot=pd.read_csv("snapshot/holdout.csv").dropna(subset=["actual","blend"])
    for c in ["origin","due","end"]:
        snapshot[c]=pd.to_datetime(snapshot[c],utc=True)
    out={"as_of":str(p.index[-1]),"config_id":key,"method":"Recorded Streamlit snapshot blend on identical origins and actuals; archived intraday replay for earlier selection. Historical receipt times not reconstructible; exploratory only.","horizons":{}}
    def candidates(t,base,target,h,settings=None):
        hist=p.loc[:t]
        if hist.empty: return {}
        quote=hist.index[-1]
        spec=specs[h]
        result={"random_walk":base}
        for months in [3,7,12,24,48]:
            train=pairs[(pairs.start>=t-pd.DateOffset(months=months))&(pairs.end<=t)]
            if len(train)<40: continue
            for variant,params in [("fixed",spec["params"]),("shallow",{"max_depth":1,"n_estimators":50,"learning_rate":.05})]:
                if settings is not None and not any(k.startswith(f"{months}m_{variant}_") for k in settings): continue
                m=fit_model(train,params)
                for w in sorted(set([float(spec["xgb_weight"]),.25,.5,1.])):
                    name=f"{months}m_{variant}_{w:g}"
                    if settings is None or name in settings:
                        result[name]=forecast(m,base,quote,target,w)[1]
        return result
    for h,offset in HORIZONS.items():
        test=snapshot[snapshot.horizon.eq(h)].sort_values("origin")
        if test.empty:
            out["horizons"][h]={"status":"no recorded incumbent targets"};continue
        cutoff=test.origin.min()
        # Earlier replay: same production elapsed-time fit, full available quote resolution.
        origins=p.groupby(p.index.tz_convert(TZ).normalize()).tail(1).index[::10]
        rows=[]
        for t in origins:
            if t<p.index[0]+pd.DateOffset(years=1) or t>=cutoff: continue
            target=t.tz_convert(TZ)+offset
            end,actual=match(p,target)
            if pd.isna(end) or end>=cutoff: continue
            pred=candidates(t,float(p.loc[t]),target,h)
            incumbent=f"48m_fixed_{float(specs[h]['xgb_weight']):g}"
            if incumbent not in pred: continue
            rows.append({k:abs(v-actual) for k,v in pred.items()})
        d=pd.DataFrame(rows)
        chosen=None
        if not d.empty:
            common=d.dropna()
            if len(common)>=5: chosen=str(common.mean().idxmin())
        # Always test fixed seven-month hypothesis and selected candidate.
        names={f"7m_fixed_{float(specs[h]['xgb_weight']):g}","random_walk"}
        if chosen: names.add(chosen)
        errors=[]
        for row in test.itertuples():
            pred=candidates(row.origin,float(row.base),row.due,h,names)
            errors.append({"origin":str(row.origin),"end":str(row.end),"production":abs(row.actual-row.blend),**{k:abs(v-row.actual) for k,v in pred.items()}})
        e=pd.DataFrame(errors)
        comparisons={}
        for name in sorted(names):
            if name not in e: continue
            a=e.dropna(subset=[name,"production"])
            if a.empty: continue
            prod=float(a.production.mean()); mae=float(a[name].mean())
            comparisons[name]={"n":len(a),"production_mae":prod,"challenger_mae":mae,"improvement_pct":100*(1-mae/prod) if prod else None}
        live=candidates(p.index[-1],float(p.iloc[-1]),p.index[-1].tz_convert(TZ)+offset,h,names|{f"48m_fixed_{float(specs[h]['xgb_weight']):g}"})
        out["horizons"][h]={"status":"retain incumbent pending independent prospective validation","selected_on_earlier_replay":chosen,"selection_n":len(d),"comparisons":comparisons,"live_replay_forecasts":live,"matched_errors":errors}
    Path("research").mkdir(exist_ok=True)
    Path("research/production_review.json").write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":
    run()
