"""Audit actual published retrospective predictions; no synthetic observations."""
import json
from pathlib import Path
from urllib.request import urlopen
import pandas as pd
def run():
    with urlopen("https://raw.githubusercontent.com/floregrin/usd-ars-forecast/main/snapshot/approved_champions.json",timeout=30) as response:
        b=json.load(response)
    out={"source":"published production snapshot","issued_at":b["issued_at"],"quote_at":b["quote_at"],"horizons":{}}
    for h,x in b["horizons"].items():
        g=pd.DataFrame(x["backtest"]).sort_values("target")
        if g.empty:continue
        g["error"]=g.prediction-g.actual
        g["target"]=pd.to_datetime(g.target,utc=True)
        def stats(z):
            return {"n":len(z),"mae":float(z.error.abs().mean()),"bias":float(z.error.mean()),"underprediction_fraction":float((z.error<0).mean())}
        out["horizons"][h]={"all":stats(g),"first_half":stats(g.iloc[:len(g)//2]),"last_half":stats(g.iloc[len(g)//2:]),"last_four":stats(g.tail(4)),"median_spacing_days":float(g.target.diff().dt.total_seconds().median()/86400),"last_target":str(g.target.iloc[-1]),"config":x["config"],"limitation":"Published snapshot omits origin and matched actual timestamps; cannot verify target matching or directional skill from these rows alone."}
    Path("research/boundary_diagnostics.json").write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":run()
