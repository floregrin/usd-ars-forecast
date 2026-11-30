"""Policy-driven FX archive maintenance; run from repository root."""
import json
import sqlite3
import time
from pathlib import Path
import pandas as pd
from usd_ars_worker import DDL, bootstrap, fetch, now

def retry(fn):
    for attempt in range(3):
        try:
            return fn()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)

def run(db_path="usd_ars.sqlite"):
    stamp = now()
    report = {"as_of": str(stamp), "actions": [], "status": "failed"}
    path = Path("research/data_health.json")
    path.parent.mkdir(exist_ok=True)
    try:
        with sqlite3.connect(db_path) as db:
            db.executescript(DDL)
            if not db.execute("SELECT 1 FROM chunks WHERE name='initialized'").fetchone():
                retry(lambda: bootstrap(db, stamp))
                report["actions"].append("bootstrap")
            for interval, days in [("1h", 14), ("1m", 7)]:
                count = retry(lambda: fetch(db, stamp-pd.Timedelta(days=days), stamp, interval))
                report["actions"].append({"interval": interval, "received": count})
            latest, count = db.execute("SELECT MAX(bar_end), COUNT(*) FROM prices").fetchone()
            if latest is None:
                raise RuntimeError("Empty archive")
            age = (stamp-pd.Timestamp(latest, unit="s", tz="UTC")).total_seconds()/3600
            report.update(age_hours=age, observations=count)
            bad = db.execute("SELECT COUNT(*) FROM quotes WHERE close<=0 OR bar_end>?", (int(stamp.timestamp()),)).fetchone()[0]
            if bad or age>96 or age<0:
                raise RuntimeError("Archive quality gate failed")
            db.commit()
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            report["status"] = "passed"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        path.write_text(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    run()
