"""Audit actual published retrospective predictions; no synthetic observations."""
import json
from pathlib import Path
import pandas as pd
def run():
    b=json.loads(Path("snapshot/approved_champions.json").read_text())
    out={"source":"published production snapshot","issued_at":b["issued_at"],"quote_at":b["quote_at"],"horizons":{}}
    for h,x in b["horizons"].items():
        g=pd.DataFrame(x["backtest"])
        if g.empty:continue
        g=g.sort_values("target")
        g["error"]=g.prediction-g.actual
        g["target"]=pd.to_datetime(g.target,utc=True)
        def stats(z):
            return {"n":len(z),"mae":float(z.error.abs().mean()) if len(z) else None,"bias":float(z.error.mean()) if len(z) else None,"underprediction_fraction":float((z.error<0).mean()) if len(z) else None}
        out["horizons"][h]={"all":stats(g),"first_half":stats(g.iloc[:len(g)//2]),"last_half":stats(g.iloc[len(g)//2:]),"last_four":stats(g.tail(4)),"median_spacing_days":float(g.target.diff().dt.total_seconds().median()/86400) if len(g)>1 else None,"last_target":str(g.target.iloc[-1]),"config":x["config"],"limitation":"Retrospective diagnostic; not independent prospective validation."}
    Path("research/boundary_diagnostics.json").write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":run()
