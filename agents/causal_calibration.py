"""Fixed exploratory long-horizon bias/weight calibration, never a promotion rule."""
from datetime import datetime
from statistics import median

MIN_MATURED=4
SHRINKAGE=8
WEIGHTS=(0.0,0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50)

def causal_adjustments(rows, origin, base, incumbent, raw, incumbent_weight):
    """Use only matched targets strictly earlier than the forecast origin.

    Retrospective archive timestamps are not proof of real-time data availability.
    Fixed constants are not selected by evaluating the current target.
    """
    cutoff=datetime.fromisoformat(str(origin))
    matured=[r for r in rows if datetime.fromisoformat(r["actual_at"])<cutoff][-12:]
    n=len(matured)
    if n<MIN_MATURED:
        return {"bias_corrected":incumbent,"causal_weight":incumbent,
                "selected_weight":incumbent_weight,"matured_n":n,"adjustment":0.0}
    shrink=n/(n+SHRINKAGE)
    correction=shrink*median(r["actual"]-r["incumbent"] for r in matured)
    correction=max(-0.10*base,min(0.10*base,correction))
    # Choose using only earlier realized losses; tie-break toward the incumbent.
    grid=sorted(set((*WEIGHTS,incumbent_weight)))
    def loss(w):
        return sum(abs(r["base"]+w*(r["raw_xgb"]-r["base"])-r["actual"]) for r in matured)/n
    selected=min(grid,key=lambda w:(loss(w),abs(w-incumbent_weight),w))
    weight=incumbent_weight+shrink*(selected-incumbent_weight)
    return {"bias_corrected":max(0.01,incumbent+correction),
            "causal_weight":max(0.01,base+weight*(raw-base)),
            "selected_weight":weight,"matured_n":n,"adjustment":correction}
