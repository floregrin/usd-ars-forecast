"""Bounded challenger search with chronological selection and reserved review."""
import json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from xgboost import XGBRegressor
from fx_model import HORIZONS, match

def run():
    with sqlite3.connect("usd_ars.sqlite") as db:
        q=pd.read_sql_query("SELECT bar_end,close FROM prices ORDER BY bar_end",db)
    p=pd.Series(q.close.to_numpy(),index=pd.to_datetime(q.bar_end,unit="s",utc=True))
    daily=p.groupby(p.index.normalize()).tail(1)
    r=np.log(daily).diff()
    f=pd.DataFrame({"momentum":np.log(daily/daily.shift(5)),"vol":r.rolling(20).std(),"drift":r.rolling(20).mean()})
    # Intraday realized volatility, computed only from quotes preceding each issue.
    hourly=p.resample("1h").last().dropna()
    hv=np.log(hourly).diff().pow(2).rolling("24h").sum().pow(.5)
    f["intraday_vol"]=hv.reindex(f.index,method="ffill")
    sources={}
    for name,ticker in [("merval","^MERV")]:
        try:
            x=yf.Ticker(ticker).history(period="5y",interval="1d",auto_adjust=False,raise_errors=True)["Close"]
            x.index=pd.to_datetime(x.index.date,utc=True)+pd.Timedelta(days=1)
            f[name]=np.log(x).diff().reindex(f.index,method="ffill",tolerance=pd.Timedelta(days=5))
            sources[name]="Yahoo; conservative next-day availability"
        except Exception as e:
            sources[name]=str(e)
    # Optional independently maintained, point-in-time country risk CSV.
    path=Path("data/country_risk.csv")
    if path.exists():
        x=pd.read_csv(path)
        s=pd.Series(x.value.to_numpy(),index=pd.to_datetime(x.available_at,utc=True)).sort_index()
        f["country_risk"]=np.log(s.where(s>0)).diff().reindex(f.index,method="ffill",tolerance=pd.Timedelta(days=5))
        sources["country_risk"]="CSV available_at timestamps"
    else:
        sources["country_risk"]="unavailable: requires verified timestamped source"
    features={"fx":["momentum","vol","drift"],"intraday":["momentum","vol","drift","intraday_vol"]}
    for name in ["merval","country_risk"]:
        if name in f and f[name].notna().sum()>100:
            features[name]=features["fx"]+[name]
    output={"as_of":str(p.index[-1]),"sources":sources,"horizons":{}}
    for h,offset in HORIZONS.items():
        d=f.copy()
        d["base"]=daily
        targets=[match(p,t+offset) for t in d.index]
        d["end"]=[a for a,b in targets]
        d["actual"]=[b for a,b in targets]
        d=d.dropna(subset=["end","actual"])
        if len(d)<150:
            continue
        split=d.index[int(.65*len(d))]
        review=d.index[int(.82*len(d))]
        selection=d[(d.index>=split)&(d["end"]<review)].iloc[::10]
        test=d[d.index>=review].iloc[::10]
        if len(selection)<5 or len(test)<5:
            continue
        def predict(t,row,cols,months,depth,trees):
            if months=="adaptive":
                months=7 if row["vol"]>row["drift"].__abs__() else 24
            tr=d[(d.index>=t-pd.DateOffset(months=months))&(d["end"]<=t)&(d.index<t)].dropna(subset=cols)
            if len(tr)<30 or row[cols].isna().any():
                return np.nan
            m=XGBRegressor(max_depth=depth,n_estimators=trees,learning_rate=.05,n_jobs=1,random_state=42)
            m.fit(tr[cols],np.log(tr.actual/tr.base))
            return float(row.base*np.exp(m.predict(row[cols].to_frame().T.astype(float))[0]))
        best=None
        baseline=float(abs(selection.actual-selection.base).mean())
        for name,cols in features.items():
            for months in [3,7,12,24,48,"adaptive"]:
                for depth,trees in [(1,40),(3,80)]:
                    pred=np.array([predict(t,row,cols,months,depth,trees) for t,row in selection.iterrows()])
                    if not np.isfinite(pred).all(): continue
                    for w in [0.25,.5,.75,1.]:
                        mae=float(abs(selection.actual-(selection.base+w*(pred-selection.base))).mean())
                        if mae<baseline and (best is None or mae<best["selection_mae"]):
                            best=dict(features=name,months=months,depth=depth,trees=trees,weight=w,selection_mae=mae)
        if best is None:
            output["horizons"][h]={"candidate":"random_walk","forecast":float(p.iloc[-1])}
            continue
        cols=features[best["features"]]
        def blended(t,row):
            v=predict(t,row,cols,best["months"],best["depth"],best["trees"])
            return float(row.base+best["weight"]*(v-row.base))
        pred=np.array([blended(t,row) for t,row in test.iterrows()])
        current=f.iloc[-1].copy()
        current["base"]=float(p.iloc[-1])
        live=blended(f.index[-1],current)
        if not np.isfinite(pred).all() or not np.isfinite(live):
            continue
        output["horizons"][h]={"candidate":best,"forecast":live,"base":float(p.iloc[-1]),
            "review":[{"issue":str(t),"end":str(row["end"]),"candidate_error":float(abs(row.actual-v)),"baseline_error":float(abs(row.actual-row.base))} for (t,row),v in zip(test.iterrows(),pred)]}
    Path("research").mkdir(exist_ok=True)
    Path("research/challengers.json").write_text(json.dumps(output,indent=2,allow_nan=False))

if __name__=="__main__":
    run()
