"""Deterministic exploratory evidence, separate from methodological review."""
import math

def assess(report):
    out={}
    for h,r in report.get("horizons",{}).items():
        a,b,c=(r[k] for k in ("incumbent","candidate","random_walk"))
        def gain(x,y):
            return (x-y)/x if x>0 else None
        u=r.get("paired_uncertainty",{})
        out[h]={"n":r["n"],"mae_gain":gain(a["mae"],b["mae"]),
                "rmse_gain":gain(a["rmse"],b["rmse"]),
                "baseline_mae_gain":gain(c["mae"],b["mae"]),
                "edge_mae_gain":gain(a["edge_mae"],b["edge_mae"]),
                "incumbent_bias":a["bias"],"candidate_bias":b["bias"],
                "absolute_bias_improved":abs(b["bias"])<abs(a["bias"]),
                "nonoverlap_n":u.get("nonoverlap_n"),"ci95":u.get("ci95"),
                "mae_outcome":"improved" if b["mae"]<a["mae"] else "worse" if b["mae"]>a["mae"] else "tie",
                "evidence":"exploratory_only"}
    return out

def criterion(plan, evidence):
    rule=plan.get("primary_test")
    if not isinstance(rule,dict):return "not_preregistered"
    h=rule.get("horizon"); threshold=rule.get("min_mae_gain")
    if h not in evidence or not isinstance(threshold,(int,float)) or isinstance(threshold,bool) or not math.isfinite(threshold) or not 0<=threshold<=1:return "not_evaluable"
    gain=evidence[h]["mae_gain"]
    if gain is None:return "not_evaluable"
    return "exploratory_threshold_met" if gain>=threshold else "exploratory_threshold_not_met"
