"""Exploratory paired diagnostics; never a promotion gate."""
import math
from datetime import datetime
def paired_metrics(rows):
    rows=sorted(rows,key=lambda r:r["origin"])
    d=[abs(r["incumbent"]-r["actual"])-abs(r["prediction"]-r["actual"]) for r in rows]
    n=len(d)
    if not n:return {"n":0}
    ts=lambda s:datetime.fromisoformat(s).timestamp()/86400
    t=[ts(r["origin"]) for r in rows]
    lag=max(1,max(ts(r["actual_at"])-ts(r["origin"]) for r in rows))
    mean=sum(d)/n
    u=[v-mean for v in d]
    chosen=[]; end=-math.inf
    for r,v in zip(rows,d):
        if ts(r["origin"])>end:
            chosen.append(v);end=ts(r["actual_at"])
    out={"n":n,"mean_loss_gain":mean,"bandwidth_days":lag,"span_days":t[-1]-t[0],"nonoverlap_n":len(chosen),"nonoverlap_gain":sum(chosen)/len(chosen),"ci95":None,"exploratory_only":True}
    if n>=20 and t[-1]-t[0]>=8*lag:
        var=sum(u[i]*u[j]*max(0,1-abs(t[i]-t[j])/lag) for i in range(n) for j in range(n))/(n*(n-1))
        se=math.sqrt(max(0,var))
        if se>0:out["ci95"]=[mean-1.96*se,mean+1.96*se]
    return out
