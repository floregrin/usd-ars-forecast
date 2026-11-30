"""Review frozen challenger predictions; publish only evidence-supported choices."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from fx_model import HORIZONS

def run():
    root=Path("research")
    data=json.loads((root/"challengers.json").read_text())
    out={"as_of":data["as_of"],"sources":data["sources"],"horizons":{}}
    for h,offset in HORIZONS.items():
        c=data["horizons"].get(h,{})
        rows=pd.DataFrame(c.get("review",[]))
        result={"status":"insufficient independent evidence","candidate":c.get("candidate")}
        if not rows.empty:
            # Greedy non-overlapping forecast intervals, conservative for long horizons.
            keep=[]; end=None
            for i,row in rows.iterrows():
                t=pd.Timestamp(row.issue)
                if end is None or t>=end:
                    keep.append(i); end=pd.Timestamp(row.end)
            a=rows.loc[keep]
            diff=(a.baseline_error-a.candidate_error).to_numpy()
            result.update(n=len(a),candidate_mae=float(a.candidate_error.mean()),baseline_mae=float(a.baseline_error.mean()))
            if len(a)>=20:
                rng=np.random.default_rng(42)
                # Block bootstrap retains some serial dependence.
                n=len(diff); block=5
                starts=rng.integers(0,n,size=(2000,int(np.ceil(n/block))))
                idx=(starts[:,:,None]+np.arange(block))%n
                means=diff[idx.reshape(2000,-1)[:,:n]].mean(axis=1)
                lower=float(np.quantile(means,.05/7))
                result["lower_bound_improvement"]=lower
                if lower>0 and result["candidate_mae"]<.95*result["baseline_mae"]:
                    result.update(status="challenger passes exploratory gate",forecast=c["forecast"])
                else:
                    result.update(status="random walk preferred",forecast=c["base"])
        if c.get("candidate")=="random_walk":
            result["status"]="random walk selected in development; not independently confirmed"
            result["forecast"]=c["forecast"]
        out["horizons"][h]=result
    (root/"champions.json").write_text(json.dumps(out,indent=2,allow_nan=False))

if __name__=="__main__":
    run()
