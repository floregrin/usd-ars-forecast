"""Fixed, non-LLM research protocol; no registration or promotion."""
import json, math, sqlite3
from pathlib import Path
import pandas as pd
from fx_model import HORIZONS,TZ,make_pairs,match
from model_engine import predict
from agents.scientific_metrics import paired_metrics
from agents.causal_calibration import causal_adjustments, WEIGHTS, MIN_MATURED, SHRINKAGE

def drift(history,target,compound):
    h=history.tail(252)
    x=(h.index-h.index[0]).total_seconds().to_numpy()/86400
    y=[math.log(v) if compound else float(v) for v in h]
    xm=sum(x)/len(x); ym=sum(y)/len(y)
    slope=sum((a-xm)*(b-ym) for a,b in zip(x,y))/sum((a-xm)**2 for a in x)
    days=(target-h.index[-1]).total_seconds()/86400
    base=float(h.iloc[-1])
    return base*math.exp(slope*days) if compound else max(0.01,base+slope*days)

def main():
    cfg=json.loads(Path("approved_champions.json").read_text())["horizons"]
    with sqlite3.connect("usd_ars.sqlite") as db:
        q=pd.read_sql_query("SELECT bar_end,close FROM prices ORDER BY bar_end",db)
    p=pd.Series(q.close.to_numpy(),index=pd.to_datetime(q.bar_end,unit="s",utc=True))
    daily=p.groupby(p.index.tz_convert(TZ).normalize()).tail(1)
    pairs=make_pairs(p)
    report={"protocol":"fixed_v2","evidence":"retrospective_exploratory","calibration":{"availability":"matched actual timestamp strictly before origin; not first-seen proof","minimum_matured":MIN_MATURED,"shrinkage":SHRINKAGE,"weight_grid":WEIGHTS,"bias_cap_fraction_of_base":0.10,"max_matured_rows":12},"quote_at":str(p.index[-1]),"horizons":{}}
    for h in ("6M","1Y"):
        s=cfg[h]; rows=[]
        for t in daily.index[::10]:
            target=t.tz_convert(TZ)+HORIZONS[h]
            if target+pd.Timedelta(hours=48)>p.index[-1] or t<p.index[0]+pd.DateOffset(years=2):continue
            end,actual=match(p,target)
            if pd.isna(end):continue
            hist=daily.loc[:t];base=float(hist.iloc[-1])
            inc=predict(s,pairs,t,base,target)
            if inc is None:continue
            if s.get("method","xgboost_blend")!="xgboost_blend":continue
            raw=predict({**s,"xgb_weight":1.0},pairs,t,base,target)
            if raw is None:continue
            recent=math.log(base/float(hist.iloc[-min(63,len(hist))]))
            regime="fast_depreciation" if recent>0.05 else "other"
            weight=0.30 if regime=="fast_depreciation" else 0.05
            calibrated=causal_adjustments(rows,t,base,inc,raw,float(s["xgb_weight"]))
            rows.append({"origin":str(t),"target":str(target),"actual_at":str(end),"actual":float(actual),"base":base,"incumbent":inc,"no_change":base,"linear":drift(hist,target,False),"compound":drift(hist,target,True),"adaptive_xgb":base+weight*(raw-base),"raw_xgb":raw,"regime":regime,**calibrated,**{f"weight_{w:.2f}":base+w*(raw-base) for w in WEIGHTS}})
        def evaluate(sample):
            out={}
            for k in ("incumbent","no_change","linear","compound","adaptive_xgb","raw_xgb","bias_corrected","causal_weight",*(f"weight_{w:.2f}" for w in WEIGHTS)):
                if not sample:continue
                e=[r[k]-r["actual"] for r in sample]
                out[k]={"n":len(e),"mae":sum(map(abs,e))/len(e),"rmse":math.sqrt(sum(v*v for v in e)/len(e)),"bias":sum(e)/len(e),"edge_mae":sum(map(abs,e[-4:]))/len(e[-4:]),"underprediction_fraction":sum(v<0 for v in e)/len(e),"paired":paired_metrics([{**r,"prediction":r[k]} for r in sample])}
            return out
        report["horizons"][h]={"all":evaluate(rows),"regimes":{g:evaluate([r for r in rows if r["regime"]==g]) for g in ("fast_depreciation","other")},"matured_only":evaluate([r for r in rows if r["matured_n"]>=MIN_MATURED]),"calibration_coverage":{"eligible":sum(r["matured_n"]>=MIN_MATURED for r in rows),"total":len(rows)},"rows":rows}
    Path("research/fixed_protocol.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
