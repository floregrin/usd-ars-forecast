"""Run beside usd_ars.sqlite with streamlit run usd_ars_dashboard.py."""
import os
import json
from urllib.request import urlopen
import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

TZ = "America/Argentina/Buenos_Aires"
DB = Path(os.getenv("USD_ARS_DB", "usd_ars.sqlite")).resolve()
HORIZONS = ["1D", "7D", "14D", "1M", "3M", "6M", "1Y"]
MODELS = {"base_price": ("No change", "#596981"), "predicted_price": ("XGBoost", "#bd580e"),
          "blend_price": ("Blend", "#805a9f")}


def local(seconds):
    return pd.to_datetime(seconds, unit="s", utc=True).tz_convert(TZ)


def draw(history, row):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history.index, history, color="#10745e", label="Daily close")
    for field, (label, color) in MODELS.items():
        ax.plot([local(row.base_quote_at), local(row.target_at)], [row.base_price, row[field]],
                "o--", color=color, markersize=4, label=label)
    finish(fig, ax)


def finish(fig, ax):
    ax.set_ylabel("ARS per USD")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


SNAPSHOT = Path(__file__).with_name("snapshot")


METRIC_HELP = {
    "selection_n": "Matched forecasts in the earlier period used to select model settings and blend weight.",
    "test_issued": "Historical forecasts reconstructed for the later test period.",
    "test_scored": "Test forecasts with a quote at or within 48 hours after the target. Each contributes one point per plotted line.",
    "xgb_weight": "Fraction of the XGBoost price move retained by the tuned blend. The remainder goes to no change.",
    "baseline_MAE": "Mean absolute error when carrying the starting price forward.",
    "XGB_MAE": "Mean absolute error of the full XGBoost forecast.",
    "half_MAE": "Mean absolute error of the midpoint between no change and XGBoost.",
    "tuned_MAE": "Mean absolute error of the blend selected for this horizon.",
}


def historical_panel():
    horizon = st.select_slider("Historical backtest horizon", HORIZONS, key="backtest_horizon")
    summary = pd.read_csv(SNAPSHOT/"metrics.csv").set_index("horizon")
    columns = {name: st.column_config.NumberColumn(help=meaning, format="%.2f" if name.endswith("MAE") or name == "xgb_weight" else "%d")
               for name, meaning in METRIC_HELP.items()}
    st.metric("Deployed champion MAE", f"{summary.loc[horizon, 'tuned_MAE']:.2f}")
    st.caption(f"{int(summary.loc[horizon, 'test_scored'])} scored forecasts · retrospective holdout")
    st.caption("Errors are in ARS per USD. Lower is better. The chart shows the scored test forecasts.")
    with st.expander("Champion MAE across horizons"):
        st.bar_chart(summary["tuned_MAE"])
    g = pd.read_csv(SNAPSHOT/"holdout.csv")
    g = g.loc[g.horizon.eq(horizon)].dropna(subset=["actual"])
    fig, ax = plt.subplots(figsize=(10, 4))
    target = pd.to_datetime(g.due, utc=True).dt.tz_convert(TZ)
    for field, label in [("actual","Matched close"),("blend","Deployed champion")]:
        ax.plot(target,g[field],marker=".",label=label)
    ax.set_title(f"{horizon} backtest · {len(g)} scored forecasts")
    ax.set_xlabel("Historical target date")
    finish(fig, ax)


def prospective_panel(h,version):
    st.caption("Prospective validation only — no reconstructed forecasts.")
    path=SNAPSHOT/"prospective.json"
    if not path.exists():
        st.info("Awaiting first prospective publication.")
        return
    state=json.loads(path.read_text())
    rows=[r for r in state["rows"] if r["horizon"]==h and r["version"]==version]
    scored=[r for r in rows if r["status"]=="scored"]
    st.metric("Live champion MAE",f"{sum(abs(r['actual']-r['prediction']) for r in scored)/len(scored):.2f}" if scored else "Not yet available")
    st.caption(f"{len(scored)} scored · {sum(r['status']=='pending' for r in rows)} pending · {sum(r['status']=='unmatched' for r in rows)} unmatched · {version}")
    if scored:
        g=pd.DataFrame(scored).sort_values("target")
        fig,ax=plt.subplots(figsize=(10,4))
        t=pd.to_datetime(g.target,utc=True)
        ax.plot(t,g.actual,"o-",label="Actual")
        ax.plot(t,g.prediction,"o-",label="Issued champion")
        finish(fig,ax)
    else:
        st.info("Waiting for actual forecasts to mature.")
    trial=state["trials"].get(h)
    if trial:st.caption(f"Shadow trial: {trial['status']} · {trial['gate']['n']}/{trial['gate'].get('required',20)} prospective pairs")
    with st.expander("Promotion history"):
        st.write([r for r in state["decisions"] if r["horizon"]==h])

def approved_panel(bundle):
    forecast_tab, backtest_tab, lab = st.tabs(["Forecast","Backtesting","AI Research Lab"])
    with forecast_tab:
        h=st.select_slider("Prediction horizon",HORIZONS,key="approved_forecast")
        row=bundle["horizons"][h]
        st.metric("Approved champion prediction",f"{row['prediction']:,.2f}")
        a,b=st.columns(2)
        a.metric("Reference USD/ARS",f"{bundle['base_price']:,.2f}")
        b.metric("Target date",pd.Timestamp(row["target"]).tz_convert(TZ).strftime("%d %b %Y"))
        st.caption(f"Updated {pd.Timestamp(bundle['issued_at']).tz_convert(TZ):%d %b %Y}")
        with st.expander("Forecast details"):
            st.write({"Quote time":bundle["quote_at"],"Issue time":bundle["issued_at"],"Target time":row["target"]})
        if pd.Timestamp.now(tz="UTC")-pd.Timestamp(bundle["quote_at"])>pd.Timedelta(hours=24):
            st.warning("Quote snapshot is more than 24 hours old.")
        st.caption(f"Model version: {row['version']}")
        hist=pd.DataFrame(bundle["history"])
        fig,ax=plt.subplots(figsize=(10,4))
        ax.plot(pd.to_datetime(hist.time,utc=True),hist.close,label="Actual")
        ax.plot([pd.Timestamp(bundle["quote_at"]),pd.Timestamp(row["target"])],[bundle["base_price"],row["prediction"]],"o--",label="Approved champion")
        finish(fig,ax)
        with st.expander("Approved model configuration"):
            st.json(row["config"])
    with backtest_tab:
        h=st.select_slider("Backtesting horizon",HORIZONS,key="approved_backtest")
        row=bundle["horizons"][h]
        historical,live=st.tabs(["Historical performance","Live validation"])
        with historical:
            st.metric("Historical champion MAE",f"{row['mae']:.2f}" if row["mae"] is not None else "Unavailable")
            st.caption(f"{row['n']} matched historical forecasts · ARS per USD")
            st.caption("Retrospective reconstruction; not independent prospective evidence.")
            g=pd.DataFrame(row["backtest"])
            if not g.empty:
                g=g.sort_values("target")
                fig,ax=plt.subplots(figsize=(10,4))
                t=pd.to_datetime(g.target,utc=True).dt.tz_convert(TZ)
                for field,label in [("actual","Actual"),("no_change","No Change"),("previous_champion","Previous Champion"),("current_champion","Current Champion")]:
                    if field in g:
                        ax.plot(t,g[field],"o-",label=label)
                if "current_champion" not in g:
                    ax.plot(t,g.prediction,"o-",label="Current Champion (legacy snapshot)")
                ax.set_title(f"{h} historical champion comparison")
                finish(fig,ax)
                st.write(row.get("metrics",{}))
                with st.expander("Champion methodologies"):
                    st.json({"current":row["config"],"previous":row.get("previous_config")})
                st.download_button("Download matched historical forecasts",g.to_csv(index=False),f"{h}_champions.csv")
        with live:
            prospective_panel(h,row["version"])
    with lab:
        ai_lab()

def show_snapshot():
    p=SNAPSHOT/"approved_champions.json"
    if p.exists():
        bundle=json.loads(p.read_text())
        cfg=json.loads(Path(__file__).with_name("approved_champions.json").read_text())
        if all(bundle["horizons"][h]["config"]==cfg["horizons"][h] for h in HORIZONS):
            approved_panel(bundle)
            return
        st.warning("Approved configuration changed; awaiting matching forecast publication.")
        ai_lab()
        return
    else:
        st.info("Awaiting first approved champion snapshot; displaying previous production snapshot below.")

    if not (SNAPSHOT/"forecast.csv").exists():
        st.info("Run the tuning notebook to generate the dashboard snapshot.")
        return
    forecast, monitoring, lab = st.tabs(["Forecast", "Backtesting", "AI Research Lab"])
    with lab:
        ai_lab()
    with forecast:
        h = st.select_slider("Prediction horizon", HORIZONS)
        batch = pd.read_csv(SNAPSHOT/"forecast.csv").set_index("horizon")
        row = batch.loc[h].copy()
        for k in ("issued_at","base_quote_at","target_at"):
            row[k] = int(pd.Timestamp(row[k]).timestamp())
        st.caption(f"Historical snapshot as of {local(row.issued_at):%d %b %Y %H:%M} ART · "
                   f"Target {local(row.target_at):%d %b %Y %H:%M} ART · "
                   f"XGBoost weight {row.xgb_weight:.0%}")
        st.metric("Deployed champion (tuned blend)", f"{row.blend_price:,.2f}")
        st.caption("Current production model; exploratory research winners are not automatically deployed.")
        with st.expander("Alternative forecasts"):
            st.write({"No change":float(row.base_price),"XGBoost":float(row.predicted_price)})
        hist = pd.read_csv(SNAPSHOT/"history.csv")
        hist.index = pd.to_datetime(hist.time,utc=True).dt.tz_convert(TZ)
        draw(hist.close,row)
    with monitoring:
        historical_panel()


@st.fragment(run_every="60s")
def render():
    if (SNAPSHOT/"approved_champions.json").exists() or not DB.is_file():
        show_snapshot()
        return
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        batch = pd.read_sql_query("SELECT * FROM forecasts WHERE issued_at="
                                  "(SELECT MAX(issued_at) FROM forecasts) ORDER BY target_at", db)
        if batch.empty:
            st.info("Waiting for the first forecast.")
            return
        horizon = st.select_slider("Prediction horizon", HORIZONS, value="1D")
        row = batch.set_index("horizon").loc[horizon]
        issued = int(row.issued_at)
        forecast, monitor, historical = st.tabs(["Forecast", "Live backtesting", "Historical backtest"])
        with historical:
            if (SNAPSHOT/"metrics.csv").exists():
                historical_panel()
        with forecast:
            st.caption(f"Issued {local(issued):%d %b %Y %H:%M:%S} ART · "
                       f"Base quote {local(row.base_quote_at):%d %b %Y %H:%M} ART · "
                       f"Target {local(row.target_at):%d %b %Y %H:%M:%S} ART")
            for col, (field, (label, _)) in zip(st.columns(3), MODELS.items()):
                col.metric(label, f"{row[field]:,.2f}")
            cutoff = int((local(issued)-pd.DateOffset(years=1)).timestamp())
            history = pd.read_sql_query("SELECT bar_end,close FROM prices WHERE "
                                        "bar_end BETWEEN ? AND ? AND first_seen<=? ORDER BY bar_end",
                                        db, params=(cutoff, int(row.base_quote_at), issued))
            history.index = local(history.bar_end.to_numpy())
            history = history.close.groupby(history.index.normalize()).tail(1)
            draw(history, row)
        with monitor:
            # Group daily fits that share the same deployed configuration.
            family = row.model_version.rsplit("/", 1)[0]+"/%"
            st.caption(f"Forecast family: {family[:-2]}")
            days = st.selectbox("Target-date window (days)", [7, 30, 90, 365], index=1)
            now = int(pd.Timestamp.now(tz="UTC").timestamp())
            start = now - days*86400
            counts = pd.read_sql_query(
                "SELECT horizon, COUNT(*) AS due, SUM(status='scored') AS scored, "
                "SUM(status='pending') AS pending, SUM(status='unmatched') AS unmatched, "
                "COUNT(DISTINCT actual_at) AS distinct_closes, "
                "AVG(ABS(actual_price-base_price)) AS no_change_MAE, "
                "AVG(ABS(actual_price-predicted_price)) AS XGB_MAE, "
                "AVG(ABS(actual_price-blend_price)) AS blend_MAE FROM forecasts "
                "WHERE target_at BETWEEN ? AND ? AND model_version LIKE ? GROUP BY horizon", db, params=(start, now, family)
            ).set_index("horizon").reindex(HORIZONS)
            for name in ["due","scored","pending","unmatched","distinct_closes"]:
                counts[name] = counts[name].fillna(0).astype(int)
            st.dataframe(counts, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                for c in counts if c.endswith("MAE")})
            rows = pd.read_sql_query("SELECT * FROM backtesting WHERE horizon=? AND target_at "
                                     "BETWEEN ? AND ? AND model_version LIKE ? ORDER BY target_at", db, params=(horizon,start,now,family))
            if rows.empty:
                st.info(f"No scored {horizon} forecasts in this window yet.")
                return
            fig, ax = plt.subplots(figsize=(10, 4))
            targets = local(rows.target_at.to_numpy())
            ax.plot(targets, rows.actual_price, color="#10745e", label="Matched close")
            for field, (label, color) in MODELS.items():
                ax.plot(targets, rows[field], "--", color=color, label=label)
            ax.set_xlabel("Forecast target time (Buenos Aires)")
            finish(fig, ax)


@st.cache_data(ttl=60)
def research_report(name):
    url="https://raw.githubusercontent.com/floregrin/usd-ars-forecast/main/research/"+name
    with urlopen(url,timeout=10) as response:
        return json.load(response)

def ai_lab():
    st.header("AI Research Lab")
    try:
        report=research_report("llm_latest.json")
        health=research_report("data_health.json")
        novel=research_report("novel_latest.json")
    except Exception:
        st.warning("Research reports temporarily unavailable. Retry shortly.")
        return
    stamp=pd.Timestamp(report["timestamp"])
    st.caption(f"Research run: {stamp.tz_convert(TZ):%d %b %Y %H:%M ART} · {report.get('model')}")
    st.caption(f"LLM input quote: {report.get('quote_at') or 'Not recorded'}")
    if report.get("status")=="deferred_provider_outage":
        st.warning("Gemini temporarily unavailable. Production publication is independent; completed exploratory cycles are retained.")
        st.caption(report.get("reason") or "Provider outage")
    st.caption(f"Historical experiment data: {novel.get('as_of','Not recorded')} · not the current LLM run or live quotes")
    if pd.Timestamp.now(tz="UTC")-stamp>pd.Timedelta(hours=24):
        st.warning("Research results are more than 24 hours old.")
    messages=report.get("messages",[])
    roles={m["role"] for m in messages if "role" in m}
    a,b=st.columns(2)
    a.metric("Agents executed",f"{len(roles)}/5")
    b.metric("Research status",report.get("status","unknown"))
    for m in reversed(messages):
        if m.get("role")=="publication_manager" and "response" in m:
            st.subheader("Latest conclusions")
            st.write(m["response"].get("summary",""))
            break
    st.subheader("Historical experiment (separate from current LLM run)")
    st.write(novel.get("spec",{}))
    table=pd.DataFrame.from_dict(novel.get("horizons",{}),orient="index").reindex(HORIZONS)
    if {"incumbent_mae","challenger_mae"}.issubset(table.columns):
        h=st.select_slider("Research horizon",HORIZONS,key="lab_horizon")
        st.bar_chart(table.loc[[h],["incumbent_mae","challenger_mae"]].T)
        st.caption(f"Matched observations: {table.loc[h,'n']} · MAE in ARS/USD")
    st.subheader("Agent activity")
    for m in messages:
        with st.expander(m.get("role",m.get("tool","Research step")).replace("_"," ").title()):
            st.write(m.get("response",m))
    with st.expander("Data quality"):
        st.json(health)
    try:
        history=research_report("lab_history.json")
        st.metric("Recorded research runs",len(history))
        st.download_button("Download research history",json.dumps(history,indent=2),"lab_history.json")
    except Exception:
        st.caption("Research history temporarily unavailable.")
    st.caption("Exploratory results; no automatic production approval.")

st.set_page_config(page_title="USD/ARS forecasts", layout="wide")
st.title("USD/ARS forecasts")
render()
