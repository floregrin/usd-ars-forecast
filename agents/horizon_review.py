"""Daily-origin retrospective comparison; separate observed ranking from approval."""
import json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from fx_model import HORIZONS, make_pairs, fit_model, forecast, load_config, match

def run():
    with sqlite3.connect("usd_ars.sqlite") as db:
        q=pd.read_sql_query("SELECT bar_end,close FROM prices ORDER BY bar_end",db)
    p=pd.Series(q.close.to_numpy(),index=pd.to_datetime(q.bar_end,unit="s",utc=True))
    daily=p[p.index<pd.Timestamp.now(tz="UTC").normalize()]
    daily=daily.groupby(daily.index.normalize()).tail(1)
    pairs=make_pairs(daily)
    specs,_=load_config()
    out={"as_of":str(p.index[-1]),"method":"daily origins; retrospective fixed production settings; overlapping errors; no automatic approval","horizons":{}}
    def predictions(t,base,target,h):
        hist=daily[daily.index<=t]
        ret=np.log(hist).diff().dropna()
        days=(target-t).total_seconds()/86400
        result={"random_walk":base}
        for name,n in [("drift_7m",150),("drift_24m",500)]:
            x=hist.tail(n)
            elapsed=(x.index[-1]-x.index[0]).total_seconds()/86400
            if elapsed>0:
                result[name]=float(base*np.exp(np.log(x.iloc[-1]/x.iloc[0])*days/elapsed))
        if len(ret)>20:
            rate=ret.ewm(span=60).mean().iloc[-1]
            result["ewma_drift"]=float(base*np.exp(rate*days*5/7))
        tr=pairs[(pairs.start>=t-pd.DateOffset(years=4))&(pairs.end<=t)]
        if len(tr)>=40:
            spec=specs[h]
            m=fit_model(tr,spec["params"])
            _,result["production_config_daily_proxy"]=forecast(m,base,t,target,spec["xgb_weight"])
        return result
    for h,offset in HORIZONS.items():
        rows=[]
        for t in daily.index:
            if t<daily.index[0]+pd.DateOffset(months=12): continue
            end,actual=match(p,t+offset)
            if pd.isna(end): continue
            pred=predictions(t,float(daily.loc[t]),t+offset,h)
            rows.append({"issue":t,"end":end,**{k:abs(v-actual) for k,v in pred.items()}})
        d=pd.DataFrame(rows)
        if d.empty:
            out["horizons"][h]={"status":"no matured targets","forecast":float(p.iloc[-1]),"selected":"random_walk"}
            continue
        # Choose on earlier matured targets, reserve later issue dates.
        split=d.issue.iloc[int(.65*len(d))]
        sel=d[d.end<split]
        test=d[d.issue>=split]
        cols=[c for c in d if c not in ["issue","end"]]
        sel=sel.dropna(subset=cols)
        test=test.dropna(subset=cols)
        chosen=min(cols,key=lambda c:sel[c].mean()) if len(sel)>=10 else "random_walk"
        scores={c:float(test[c].mean()) for c in cols} if len(test) else {}
        live=predictions(p.index[-1],float(p.iloc[-1]),p.index[-1]+offset,h)
        status="exploratory; not independently approved"
        ci=None
        if len(test)>=10 and chosen!="random_walk":
            diff=(test.random_walk-test[chosen]).to_numpy()
            block=max(1,int(np.ceil((test.end-test.issue).dt.total_seconds().median()/86400*5/7)))
            if len(diff)>=4*block:
                rng=np.random.default_rng(42)
                idx=(rng.integers(0,len(diff),size=(2000,int(np.ceil(len(diff)/block)),1))+np.arange(block))%len(diff)
                means=diff[idx.reshape(2000,-1)[:,:len(diff)]].mean(axis=1)
                ci=[float(v) for v in np.quantile(means,[.05/14,1-.05/14])]
        out["horizons"][h]={"status":status,"selected":chosen,"forecast":live.get(chosen,float(p.iloc[-1])),"selection_n":len(sel),"holdout_n":len(test),"holdout_mae":scores,"best_observed":min(scores,key=scores.get) if scores else None,"improvement_interval":ci,"all_forecasts":live}
    Path("research").mkdir(exist_ok=True)
    Path("research/horizon_review.json").write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":
    run()
