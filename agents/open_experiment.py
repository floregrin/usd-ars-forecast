"""Execute original research code in a networkless, credential-free container."""
import json, hashlib, subprocess, tempfile, sqlite3, os
from pathlib import Path
from urllib.request import urlopen
import pandas as pd
from fx_model import HORIZONS,TZ,match,make_pairs,fit_model,forecast
ROOT=Path("research")
def run(spec,cycle):
    code=spec["code"]
    if not isinstance(code,str) or len(code)>24000:raise ValueError("Invalid source")
    with urlopen("https://raw.githubusercontent.com/floregrin/usd-ars-forecast/main/approved_champions.json",timeout=20) as r:cfg=json.load(r)["horizons"]
    with sqlite3.connect("usd_ars.sqlite") as db:q=pd.read_sql_query("SELECT bar_end,close FROM prices ORDER BY bar_end",db)
    p=pd.Series(q.close.to_numpy(),index=pd.to_datetime(q.bar_end,unit="s",utc=True))
    daily=p.groupby(p.index.tz_convert(TZ).normalize()).tail(1)
    pairs=make_pairs(p)
    horizons=spec.get("horizons",["6M"])
    if not horizons or any(h not in HORIZONS for h in horizons):raise ValueError("Invalid horizons")
    out={"hypothesis":spec.get("hypothesis"),"cycle":cycle,"data_sha256":hashlib.sha256(q.to_csv(index=False).encode()).hexdigest(),"horizons":{},"method":"Exploratory rolling-origin retrospective; no production approval"}
    source=ROOT/f"generated_{os.getenv('GITHUB_RUN_ID','local')}_{cycle}.py"
    source.write_text(code)
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp);os.chmod(t,0o755)
        (t/"candidate.py").write_text(code)
        cases=[];truth=[]
        for h in horizons:
            s=cfg[h];eligible=[]
            for origin in daily.index[::10]:
                target=origin.tz_convert(TZ)+HORIZONS[h]
                end,y=match(p,target)
                if pd.notna(end) and target+pd.Timedelta(hours=48)<=p.index[-1] and origin>=p.index[0]+pd.DateOffset(years=2):eligible.append((origin,target,end,y))
            for origin,target,end,y in eligible[-24:]:
                train=pairs[(pairs.start>=origin-pd.DateOffset(months=s["months"]))&(pairs.end<=origin)]
                if len(train)<40:continue
                base=float(p.loc[origin]);inc=forecast(fit_model(train,s["params"]),base,origin,target,s["xgb_weight"])[1]
                hist=daily.loc[:origin]
                cases.append({"horizon":h,"dates":[str(x) for x in hist.index],"prices":hist.tolist(),"target":str(target),"base":base})
                truth.append((h,origin,target,end,y,inc,base))
        # Each case runs in a fresh container, so later origins are inaccessible.
        predictions=[]
        for case in cases:
            (t/"case.json").write_text(json.dumps(case))
            cmd=["docker","run","--rm","--network=none","--read-only","--cap-drop=ALL","--security-opt=no-new-privileges","--pids-limit=64","--memory=512m","--cpus=1","--user=65534:65534","--tmpfs","/tmp:size=32m","-v",str(t)+":/input:ro","python:3.11-slim","python","-I","-B","-c","import json,sys;sys.path.insert(0,'/input');from candidate import predict; print(json.dumps(float(predict(json.load(open('/input/case.json'))))))"]
            try:
                proc=subprocess.run(cmd,capture_output=True,text=True,timeout=40,check=True)
                value=float(json.loads(proc.stdout))
                if not 0<value<1e7:raise ValueError("Invalid prediction")
                predictions.append(value)
            except Exception as e:
                out.update(status="failed",error=type(e).__name__)
                break
        else:
            out["status"]="completed"
            for h in horizons:
                rows=[{"origin":str(o),"target":str(tg),"actual_at":str(e),"actual":y,"incumbent":i,"random_walk":b,"prediction":v} for (hh,o,tg,e,y,i,b),v in zip(truth,predictions) if hh==h]
                if not rows:continue
                def metrics(k):
                    errors=[r[k]-r["actual"] for r in rows]
                    return {"mae":sum(map(abs,errors))/len(rows),"bias":sum(errors)/len(rows),"edge_mae":sum(map(abs,errors[-4:]))/len(errors[-4:])}
                out["horizons"][h]={"n":len(rows),"incumbent":metrics("incumbent"),"random_walk":metrics("random_walk"),"candidate":metrics("prediction"),"rows":rows}
    out["source"]=str(source)
    (ROOT/f"open_{os.getenv('GITHUB_RUN_ID','local')}_{cycle}.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    (ROOT/"open_latest.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    return out
