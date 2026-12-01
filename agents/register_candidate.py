"""Register successfully executed research code without granting approval."""
import hashlib,json
from pathlib import Path
def register(code,report):
    root=Path("research")
    models=root/"models";models.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(code.encode()).hexdigest()
    (models/(digest+".py")).write_text(code)
    manifest=root/"candidate_models.json"
    data=json.loads(manifest.read_text()) if manifest.exists() else {}
    for h,metrics in report["horizons"].items():
        if not metrics.get("n"):continue
        spec={"method":"agent_plugin","sha256":digest,"horizon":h}
        if spec not in data.setdefault(h,[]):data[h].append(spec)
    manifest.write_text(json.dumps(data,indent=2))
