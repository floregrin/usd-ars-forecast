"""Bounded LLM research loop. No generated code execution or production writes."""
import json, os, sqlite3, subprocess, sys, time, hashlib
from agents.lab_memory import compact, context as memory_context, save

from urllib.error import HTTPError
from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime, timezone

ROOT = Path("research")
TOOLS = {"window_research", "champion_research", "continuous_review"}
MODEL = os.getenv("GEMINI_MODEL", "")
API = "https://generativelanguage.googleapis.com/v1beta/"
def request_json(path, body=None):
    key=os.environ["GEMINI_API_KEY"]
    req=Request(API+path, data=None if body is None else json.dumps(body).encode(),
                headers={"Content-Type":"application/json","x-goog-api-key":key})
    for attempt in range(5):
        try:
            with urlopen(req,timeout=90) as response:
                return json.load(response)
        except HTTPError as exc:
            detail=exc.read().decode(errors="replace").replace(key,"[REDACTED]")
            if exc.code in (500,502,503,504) and attempt<4:
                time.sleep(15*2**attempt)
                continue
            raise RuntimeError(f"Gemini HTTP {exc.code}: {detail[:1500]}") from None

def select_model():
    global MODEL
    available=[]
    page="models?pageSize=100"
    while page:
        result=request_json(page)
        available.extend(m["name"].removeprefix("models/") for m in result.get("models",[]) if "generateContent" in m.get("supportedGenerationMethods",[]))
        token=result.get("nextPageToken")
        if token:
            from urllib.parse import quote
            page="models?pageSize=100&pageToken="+quote(token,safe="")
        else:
            page=None
    if MODEL:
        if MODEL not in available: raise RuntimeError("Configured Gemini model unavailable: "+MODEL)
    else:
        preferred=["gemini-3.5-flash-lite","gemini-3.1-flash-lite"]
        candidates=[m for m in preferred if m in available]

        if not candidates: raise RuntimeError("No suitable Gemini Flash text model available: "+str(available))
        MODEL=candidates[0]
    print("Selected Gemini model:",MODEL,flush=True)

LOG = []
CALLS = 0
MAX_CALLS = 11
MAX_REPAIR_CALLS = 3
REPAIR_CALLS = 0
CYCLES = []
FINGERPRINT = None
MAX_INPUT_BYTES = 24000
def ask(role, context):
    global CALLS, REPAIR_CALLS
    if CALLS >= MAX_CALLS: raise RuntimeError("Daily research call budget reached")
    CALLS += 1
    prompt = Path("agents/prompts", role + ".md").read_text()
    payload = compact(context)
    if role == "model_validator" and "source_code" in context:
        payload["source_code"] = context["source_code"]
        if len(payload["source_code"].encode()) > 16000:
            raise RuntimeError("Source exceeds peer review context budget")
    while len(json.dumps(payload, default=str).encode()) + len(prompt.encode()) > MAX_INPUT_BYTES:
        if isinstance(payload,dict) and payload.get("memory"):
            payload.pop("memory")
        elif isinstance(payload,dict) and payload.get("reports"):
            reports_payload=payload["reports"]
            if isinstance(reports_payload,dict) and len(reports_payload)>1: reports_payload.pop(next(iter(reports_payload)))
            else: payload.pop("reports")
        else: raise RuntimeError("Research input exceeds bounded context budget")
    body = {"systemInstruction":{"parts":[{"text":prompt}]},
            "contents":[{"parts":[{"text":json.dumps(payload, default=str)}]}],
            "generationConfig":{"responseMimeType":"application/json","maxOutputTokens":8192 if role=="research_developer" else 2048}}
    print("Calling agent:",role,flush=True)
    for attempt in range(2):
        raw=request_json("models/"+MODEL+":generateContent",body)
        try:
            answer=json.loads("".join(p["text"] for p in raw["candidates"][0]["content"]["parts"] if "text" in p and not p.get("thought")))
            if not isinstance(answer,dict): raise ValueError("Expected JSON object")
            break
        except (ValueError,KeyError,IndexError,TypeError) as exc:
            LOG.append({"role":role,"status":"invalid_response","error":str(exc),"usage":raw.get("usageMetadata",{})})
            if attempt or REPAIR_CALLS>=MAX_REPAIR_CALLS: raise
            REPAIR_CALLS+=1
            body["systemInstruction"]["parts"].append({"text":"Previous response was invalid. Return a single valid JSON object with correctly escaped strings. Use plain text mathematical notation, no LaTeX escapes."})
    LOG.append({"role":role,"response":answer,"usage":raw.get("usageMetadata",{})})
    print("Agent completed:",role,flush=True)
    return answer

def reports():
    result={}
    for p in sorted(ROOT.glob("*.json")):
        if p.name not in {"llm_latest.json","lab_history.json","live_registry.json"}:
            raw=json.loads(p.read_text())
            if isinstance(raw,dict) and isinstance(raw.get("horizons"),dict):
                raw={**raw,"horizons":{h:{k:v for k,v in x.items() if k not in {"review","rows","predictions"}} if isinstance(x,dict) else x for h,x in raw["horizons"].items()}}
            result[p.name]=compact(raw)
    return result

def run():
    global FINGERPRINT
    ROOT.mkdir(exist_ok=True)
    select_model()
    with sqlite3.connect("usd_ars.sqlite") as db:
        summary=db.execute("SELECT COUNT(*), MIN(bar_end), MAX(bar_end), MAX(first_seen) FROM quotes").fetchone()
    count, earliest, latest, seen = summary
    now=datetime.now(timezone.utc)
    health=json.loads((ROOT/"data_health.json").read_text())
    if health.get("status")!="passed" or count<=0 or None in (earliest,latest,seen) or not earliest<=latest<=now.timestamp() or not latest<=seen<=now.timestamp():
        raise RuntimeError("Deterministic archive quality gate failed")
    iso=lambda v:datetime.fromtimestamp(v,timezone.utc).isoformat()
    context={"archive":{"quote_count":count,"earliest_bar":iso(earliest),"latest_bar":iso(latest),"latest_first_seen":iso(seen)},"data_health":health,"now":now.isoformat()}
    with sqlite3.connect("usd_ars.sqlite") as db:
        digest=hashlib.sha256()
        for row in db.execute("SELECT bar_end,close FROM prices ORDER BY bar_end"):
            digest.update(json.dumps(row).encode())
    for p in [Path("approved_champions.json"), *sorted(Path("agents").glob("*.py")), *sorted(Path("agents/prompts").glob("*.md")), Path("model_engine.py"), Path("fx_model.py")]:
        digest.update(p.read_bytes())
    FINGERPRINT=digest.hexdigest()
    recovery=ROOT/"recovery"/"llm_checkpoint.json"
    if recovery.exists():
        old=json.loads(recovery.read_text())
        if old.get("fingerprint")==FINGERPRINT and old.get("run_id")==os.getenv("GITHUB_RUN_ID"):
            for item in old.get("cycles",[]):
                if item.get("cycle")!=len(CYCLES) or item.get("validation_status")!="completed": break
                CYCLES.append(item)
                if item.get("validation",{}).get("methodology_consistent") is True and item["result"].get("status")=="completed" and item["result"].get("horizons"):
                    from agents.register_candidate import register
                    register(item["source_code"],item["result"])
            LOG.append({"status":"recovered","cycles":len(CYCLES)})
    data=ask("data_engineer",context)
    if data.get("proceed") is not True:
        LOG.append({"role":"data_engineer","status":"advisory_warning","rationale":data.get("rationale")})
    data={"review":data,"verified_archive":context,"deterministic_gate":"passed"}
    subprocess.run([sys.executable,"-m","agents.boundary_diagnostics"],check=True,timeout=300)
    from agents.open_experiment import run as open_run
    subprocess.run(["docker","pull","python:3.11-slim"],check=True,timeout=180)
    feedback=None; previous=None
    cycle_results=CYCLES
    if CYCLES:
        feedback=CYCLES[-1]['validation']; previous=CYCLES[-1]['result']
    for cycle in range(len(CYCLES),3):
        plan=ask("quantitative_researcher",{"data":data,"boundary":json.loads((ROOT/"boundary_diagnostics.json").read_text()),"feedback":feedback,"previous":previous,"prior_cycles":[{k:v for k,v in x.items() if k!="source_code"} for x in cycle_results],"memory":memory_context()})
        spec=ask("research_developer",{"plan":plan,"feedback":feedback,"previous":previous})
        try: result=open_run(spec,cycle)
        except Exception as e: result={"status":"failed","error":type(e).__name__}
        previous=compact(result)
        cycle_results.append({"cycle":cycle,"plan":plan,"result":previous,"validation_status":"pending","source_code":spec["code"]})
        checkpoint()
        LOG.append({"tool":"open_experiment","cycle":cycle,"status":result.get("status")})
        from agents.scientific_review import assess, criterion
        evidence=assess(result)
        outcome=criterion(plan,evidence)
        feedback=ask("model_validator",{"plan":plan,"result":previous,"source_code":spec.get("code",""),"methodology":spec.get("methodology"),"deviations":spec.get("deviations"),"verified_evidence":evidence,"hypothesis_outcome":outcome})
        feedback["verified_evidence"]=evidence
        feedback["hypothesis_outcome"]=outcome
        if spec.get("deviations") or not evidence:
            feedback["methodology_consistent"]=False
        if result.get("status")=="completed" and result.get("horizons") and feedback.get("methodology_consistent") is True:
            from agents.register_candidate import register
            register(spec["code"],result)
        cycle_results[-1].update(validation=feedback,validation_status="completed")
        checkpoint()
    # Persist scientific evidence before optional narrative generation.
    save({"timestamp":datetime.now(timezone.utc).isoformat(),"messages":LOG,"cycles":cycle_results,"reports":reports()})
    checkpoint()
    summary=[]
    for item in cycle_results:
        result=item["result"]
        summary.append({"cycle":item["cycle"],"hypothesis":str(result.get("hypothesis") or item["plan"].get("hypothesis",""))[:600],
                        "status":result.get("status"),"horizons":result.get("horizons",{}),
                        "methodology_consistent":item.get("validation",{}).get("methodology_consistent"),
                        "review":str(item.get("validation",{}).get("findings",""))[:600]})
    try:
        ask("publication_manager",{"cycles":summary})
    except Exception as exc:
        LOG.append({"role":"publication_manager","status":"narrative_unavailable","error":type(exc).__name__})
        print("::warning::Narrative unavailable; scientific evidence retained",flush=True)
    checkpoint()

def checkpoint():
    ROOT.mkdir(exist_ok=True)
    p=ROOT/"llm_checkpoint.json"
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"run_id":os.getenv("GITHUB_RUN_ID"),"fingerprint":FINGERPRINT,"cycles":CYCLES,"messages":LOG,"repair_calls":REPAIR_CALLS},indent=2))
    tmp.replace(p)

if __name__=="__main__":
    status="failed"
    try:
        if "--preflight" in sys.argv:
            select_model()
            raw=request_json("models/"+MODEL+":generateContent",{"contents":[{"parts":[{"text":"Reply with OK."}]}],"generationConfig":{"maxOutputTokens":128}})
            if not raw.get("candidates"): raise RuntimeError("Gemini preflight returned no candidates")
            print("Gemini generation preflight passed",flush=True)
        else:
            run()
        status="completed"
    finally:
        ROOT.mkdir(exist_ok=True)
        if "--preflight" not in sys.argv:
            checkpoint()
        (ROOT/("llm_preflight.json" if "--preflight" in sys.argv else "llm_latest.json")).write_text(json.dumps({"status":status,"model":MODEL,"timestamp":datetime.now(timezone.utc).isoformat(),"messages":LOG,"cycles":CYCLES},indent=2))
