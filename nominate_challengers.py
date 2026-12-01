"""Rolling research champions; production remains separately governed."""
import hashlib,json,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from fx_model import HORIZONS,TZ,make_pairs,fit_model,forecast,load_config,match

def run():
    root=Path("research");root.mkdir(exist_ok=True)
    state=root/"challenger_nominations.json"
    prior=json.loads(state.read_text()) if state.exists() else {}
    with sqlite3.connect("usd_ars.sqlite") as db:
        q=pd.read_sql_query("SELECT bar_end,close FROM prices ORDER BY bar_end",db)
    p=pd.Series(q.close.to_numpy(),index=pd.to_datetime(q.bar_end,unit="s",utc=True))
    pairs=make_pairs(p); approved=json.loads(Path("approved_champions.json").read_text())["horizons"]; specs=approved; key=hashlib.sha256(json.dumps(approved,sort_keys=True).encode()).hexdigest()
    digest=hashlib.sha256(q.to_csv(index=False).encode()).hexdigest()
    out={"as_of":str(p.index[-1]),"data_sha256":digest,"production_config":key,"horizons":{}}
    origins=p.groupby(p.index.tz_convert(TZ).normalize()).tail(1).index[::5]
    for h,offset in HORIZONS.items():
        spec=specs[h]
        if spec.get("method","xgboost_blend")!="xgboost_blend":
            out["horizons"][h]={"status":"retained; legacy grid not applicable to this method","champion":spec}
            continue
        production={"months":spec["months"],"params":spec["params"],"weight":spec["xgb_weight"]}
        old=prior.get("horizons",{}).get(h,{})
        incumbent=production
        def ident(c):return json.dumps(c,sort_keys=True)
        configs={ident(c):c for c in [production,incumbent]}
        for months in [3,7,12,24,48]:
            for params in [spec["params"],{"max_depth":1,"n_estimators":50,"learning_rate":.05}]:
                for weight in [0.,spec["xgb_weight"],.25,.5,1.]:
                    c={"months":months,"params":params,"weight":weight};configs[ident(c)]=c
        def predict(t,base,target,cs):
            cache={};result={}
            for name,c in cs.items():
                if c["weight"]==0:result[name]=base;continue
                k=(c["months"],json.dumps(c["params"],sort_keys=True))
                if k not in cache:
                    train=pairs[(pairs.start>=t-pd.DateOffset(months=c["months"]))&(pairs.end<=t)]
                    if len(train)<40:continue
                    cache[k]=fit_model(train,c["params"])
                result[name]=forecast(cache[k],base,t,target,c["weight"])[1]
            return result
        valid=[]
        for t in origins:
            if t<p.index[0]+pd.DateOffset(years=1):continue
            target=t.tz_convert(TZ)+offset;end,actual=match(p,target)
            if pd.notna(end):valid.append((t,target,end,actual))
        i=ident(incumbent);prod=ident(production)
        entry={"champion":incumbent,"previous_champion":incumbent,"status":"retained; insufficient matched evaluation"}
        if len(valid)>=20:
            split=valid[int(.65*len(valid))][0]
            sel=[v for v in valid if v[2]<split];test=[v for v in valid if v[0]>=split]
            def errors(rows,cs):
                return pd.DataFrame([{"origin":t,"end":end,**{k:abs(v-actual) for k,v in predict(t,float(p.loc[t]),target,cs).items()}} for t,target,end,actual in rows])
            a=errors(sel,configs)
            if not a.empty and i in a:
                eligible=[k for k in configs if k in a and a[k].notna().all()]
                if eligible and len(a)>=5:
                    chosen=min(eligible,key=lambda k:a[k].mean())
                    b=errors(test,{k:configs[k] for k in {i,prod,chosen}})
                    if not b.empty and all(k in b for k in {i,prod,chosen}):
                        b=b.dropna(subset=list({i,prod,chosen}))
                        if len(b):
                            scores={k:float(b[k].mean()) for k in {i,prod,chosen}}
                            gain=100*(1-scores[chosen]/scores[i]) if scores[i]>0 else None
                            # Research winner only; repeated holdouts cannot establish independent approval.
                            promote=chosen!=i and gain is not None and gain>=5 and len(b)>=20
                            entry.update(champion=configs[chosen] if promote else incumbent,challenger=configs[chosen],incumbent_mae=scores[i],production_mae=scores[prod],challenger_mae=scores[chosen],improvement_pct=gain,selection_n=len(a),holdout_n=len(b),status="research champion updated; exploratory" if promote else "research champion retained",evaluation_start=str(b.origin.min()),evaluation_end=str(b.end.max()))
        c=entry["champion"]
        live=predict(p.index[-1],float(p.iloc[-1]),p.index[-1].tz_convert(TZ)+offset,{ident(c):c})
        entry["forecast"]=live.get(ident(c))
        out["horizons"][h]=entry
    out["method"]="Same fresh archived quotes, matched origins and targets; rolling retrospective research winners, not independently approved production models. Historical receipt times unavailable."
    state.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":run()
