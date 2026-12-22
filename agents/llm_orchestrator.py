"""Bounded LLM research loop. No generated code execution or production writes."""
import json, os, sqlite3, subprocess, sys, time, hashlib
from agents.lab_memory import compact, context as memory_context, save

from urllib.error import HTTPError, URLError
import socket, ssl
from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime, timezone

ROOT = Path("research")
TOOLS = {"window_research", "champion_research", "continuous_review"}
MODEL = os.getenv("GEMINI_MODEL", "")
API = "https://generativelanguage.googleapis.com/v1beta/"
class GeminiUnavailable(RuntimeError):
    """Only explicitly transient provider/transport failures are recoverable."""

TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}

def request_json(path, body=None):
    key=os.environ["GEMINI_API_KEY"]
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing")
    req=Request(API+path, data=None if body is None else json.dumps(body).encode(),
                headers={"Content-Type":"application/json","x-goog-api-key":key})
    for attempt in range(5):
        try:
            with urlopen(req,timeout=90) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code not in TRANSIENT_HTTP:
                raise RuntimeError(f"Gemini HTTP {exc.code} (non-retryable)") from None
            reason=f"Gemini HTTP {exc.code}"
        except (URLError, TimeoutError, ConnectionError) as exc:
            cause=exc.reason if isinstance(exc,URLError) else exc
            if isinstance(cause,ssl.SSLError) or not isinstance(cause,(TimeoutError,ConnectionError,socket.gaierror)):
                raise
            reason="Gemini transient transport error: "+type(cause).__name__
        if attempt==4:
            raise GeminiUnavailable(reason+" after five attempts") from None
        time.sleep(15*2**attempt)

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
QUOTE_AT = None
MAX_INPUT_BYTES = 24000
def cycle_summary(item):
    """Keep the original hypothesis and measured outcomes, not duplicated prose or code."""
    plan=item.get("plan") or {}
    return {"cycle":item.get("cycle"),"hypothesis":str(plan.get("hypothesis",""))[:400],
            "primary_test":plan.get("primary_test"),"status":item.get("result",{}).get("status"),
            "validation_status":item.get("validation_status"),
            "methodology_consistent":item.get("validation",{}).get("methodology_consistent"),
            "verified_evidence":item.get("verified_evidence",{}),
            "hypothesis_outcome":item.get("hypothesis_outcome")}

def bounded_payload(role, context, prompt):
    """Bound optional historical context without silently shortening review evidence/code."""
    payload=compact(context)
    if role=="quantitative_researcher":
        payload["prior_cycles"]=[cycle_summary(x) for x in context.get("prior_cycles",[])]
    if role=="model_validator":
        # The reviewer must see the exact code and objective evidence, including deviations.
        for key in ("source_code","verified_evidence","hypothesis_outcome","deviations","methodology"):
            if key in context:payload[key]=context[key]
        if len(payload.get("source_code","").encode())>16000:
            raise RuntimeError("Source exceeds peer review context budget")
    # Reserve space for the JSON repair instruction and count the actual serialized payload.
    def size():return len(json.dumps(payload,default=str).encode())+len(prompt.encode())
    limit=MAX_INPUT_BYTES-256
    dropped=[]
    if role=="model_validator":
        optional=("memory","reports")
    elif role=="quantitative_researcher":
        optional=("memory","reports","previous","feedback")
    elif role=="research_developer":
        optional=("memory","reports","previous","feedback")
    else:
        optional=("memory","reports")
    for key in optional:
        if size()<=limit:break
        if key in payload:
            payload.pop(key)
            dropped.append(key)
    if role=="quantitative_researcher" and size()>limit:
        # Boundary aggregates and verified numerical prior-cycle evidence remain available.
        # Remove duplicated agent narrative, not the deterministic archive quality gate.
        if isinstance(payload.get("data"),dict):
            payload["data"].pop("review",None)
        # Keep primary outcomes; explicitly mark omission of older per-horizon detail.
        for item in payload.get("prior_cycles",[])[:-1]:
            if size()<=limit:break
            item.pop("verified_evidence",None)
            item["older_evidence_omitted"]=True
    if size()>limit:
        raise RuntimeError("Required research input exceeds bounded context budget")
    if dropped:LOG.append({"role":role,"status":"context_compacted","omitted":dropped,"input_bytes":size()})
    return payload

def ask(role, context):
    global CALLS, REPAIR_CALLS
    if CALLS >= MAX_CALLS: raise RuntimeError("Daily research call budget reached")
    prompt = Path("agents/prompts", role + ".md").read_text()
    payload = bounded_payload(role,context,prompt)
    CALLS += 1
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

def recover_checkpoint():
    recovery=ROOT/"recovery"/"llm_checkpoint.json"
    if recovery.exists():
        old=json.loads(recovery.read_text())
        if old.get("fingerprint")==FINGERPRINT and old.get("run_id")==os.getenv("GITHUB_RUN_ID"):
            for item in old.get("cycles",[]):
                if item.get("cycle")!=len(CYCLES): break
                if item.get("validation_status")=="pending":
                    # Older checkpoints lacked the metadata required to review a pending result safely.
                    if "verified_evidence" in item and "deviations" in item and "methodology" in item:
                        CYCLES.append(item)
                    break
                if item.get("validation_status")!="completed": break
                CYCLES.append(item)
                if item.get("validation",{}).get("methodology_consistent") is True and item["result"].get("status")=="completed" and item["result"].get("horizons"):
                    from agents.register_candidate import register
                    register(item["source_code"],item["result"])
            LOG.append({"status":"recovered","cycles":len(CYCLES)})

def validate_cycle(item):
    """A saved exploratory result must still pass methodological review before registration."""
    evidence=item["verified_evidence"]
    outcome=item["hypothesis_outcome"]
    result=item["result"]
    feedback=ask("model_validator",{"plan":item["plan"],"result":result,
        "source_code":item["source_code"],"methodology":item["methodology"],
        "deviations":item["deviations"],"verified_evidence":evidence,"hypothesis_outcome":outcome})
    feedback["verified_evidence"]=evidence
    feedback["hypothesis_outcome"]=outcome
    if item["deviations"] or not evidence:
        feedback["methodology_consistent"]=False
    if result.get("status")=="completed" and result.get("horizons") and feedback.get("methodology_consistent") is True:
        from agents.register_candidate import register
        register(item["source_code"],result)
    item.update(validation=feedback,validation_status="completed")
    checkpoint()
    return feedback

def fixed_summary():
    """Send concise measured outcomes, not full backtest rows, to the scientist."""
    report=json.loads((ROOT/"fixed_protocol.json").read_text())
    out={"protocol":report.get("protocol"),"evidence":report.get("evidence"),
         "quote_at":report.get("quote_at"),"horizons":{}}
    for h,v in report.get("horizons",{}).items():
        metrics=v.get("all",{})
        keys=("n","mae","rmse","bias","edge_mae","underprediction_fraction")
        out["horizons"][h]={"all":{k:{m:x[m] for m in keys if m in x}
            for k,x in metrics.items() if not k.startswith("weight_")},
            "weight_mae":{k:x.get("mae") for k,x in metrics.items() if k.startswith("weight_")},
            "calibration_coverage":v.get("calibration_coverage"),
            "matured_only":{k:{m:x[m] for m in keys if m in x}
                for k,x in v.get("matured_only",{}).items() if k in ("incumbent","bias_corrected","causal_weight")}}
    return out

def run():
    global FINGERPRINT, QUOTE_AT
    ROOT.mkdir(exist_ok=True)
    with sqlite3.connect("usd_ars.sqlite") as db:
        summary=db.execute("SELECT COUNT(*), MIN(bar_end), MAX(bar_end), MAX(first_seen) FROM quotes").fetchone()
    count, earliest, latest, seen = summary
    now=datetime.now(timezone.utc)
    health=json.loads((ROOT/"data_health.json").read_text())
    if health.get("status")!="passed" or count<=0 or None in (earliest,latest,seen) or not earliest<=latest<=now.timestamp() or not latest<=seen<=now.timestamp():
        raise RuntimeError("Deterministic archive quality gate failed")
    iso=lambda v:datetime.fromtimestamp(v,timezone.utc).isoformat()
    QUOTE_AT=iso(latest)
    context={"archive":{"quote_count":count,"earliest_bar":iso(earliest),"latest_bar":iso(latest),"latest_first_seen":iso(seen)},"data_health":health,"now":now.isoformat()}
    with sqlite3.connect("usd_ars.sqlite") as db:
        digest=hashlib.sha256()
        for row in db.execute("SELECT bar_end,close FROM prices ORDER BY bar_end"):
            digest.update(json.dumps(row).encode())
        for row in db.execute("SELECT bar_end,close,first_seen,resolution FROM quotes ORDER BY bar_end,first_seen,resolution,close"):
            digest.update(json.dumps(row).encode())
    for p in [Path("approved_champions.json"), *sorted(Path("agents").glob("*.py")), *sorted(Path("agents/prompts").glob("*.md")), Path("model_engine.py"), Path("fx_model.py")]:
        digest.update(p.read_bytes())
    FINGERPRINT=digest.hexdigest()
    recover_checkpoint()
    checkpoint()
    select_model()
    data=ask("data_engineer",context)
    if data.get("proceed") is not True:
        LOG.append({"role":"data_engineer","status":"advisory_warning","rationale":data.get("rationale")})
    data={"review":data,"verified_archive":context,"deterministic_gate":"passed"}
    from agents.open_experiment import run as open_run
    subprocess.run(["docker","pull","python:3.11-slim"],check=True,timeout=180)
    feedback=None; previous=None
    cycle_results=CYCLES
    if CYCLES:
        if CYCLES[-1]["validation_status"]=="pending":
            validate_cycle(CYCLES[-1])
        feedback=CYCLES[-1]['validation']; previous=CYCLES[-1]['result']
    for cycle in range(len(CYCLES),3):
        plan=ask("quantitative_researcher",{"data":data,"boundary":json.loads((ROOT/"boundary_diagnostics.json").read_text()),"fixed_protocol":fixed_summary(),"feedback":feedback,"previous":previous,"prior_cycles":[{k:v for k,v in x.items() if k!="source_code"} for x in cycle_results],"memory":memory_context()})
        spec=ask("research_developer",{"plan":plan,"feedback":feedback,"previous":previous})
        try: result=open_run(spec,cycle)
        except (ValueError, KeyError) as e: result={"status":"failed","error":type(e).__name__}
        from agents.scientific_review import assess, criterion
        evidence=assess(result)
        outcome=criterion(plan,evidence)
        item={"cycle":cycle,"plan":plan,"result":compact(result),"validation_status":"pending",
              "source_code":spec["code"],"methodology":spec.get("methodology"),
              "deviations":spec.get("deviations"),"verified_evidence":evidence,"hypothesis_outcome":outcome}
        cycle_results.append(item)
        checkpoint()
        LOG.append({"tool":"open_experiment","cycle":cycle,"status":result.get("status")})
        feedback=validate_cycle(item)
        previous=item["result"]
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
    except GeminiUnavailable as exc:
        LOG.append({"role":"publication_manager","status":"narrative_unavailable","error":str(exc)})
        print("::warning::Narrative unavailable; scientific evidence retained",flush=True)
        raise
    checkpoint()

def checkpoint():
    ROOT.mkdir(exist_ok=True)
    p=ROOT/"llm_checkpoint.json"
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"run_id":os.getenv("GITHUB_RUN_ID"),"fingerprint":FINGERPRINT,"cycles":CYCLES,"messages":LOG,"repair_calls":REPAIR_CALLS},indent=2))
    tmp.replace(p)

def main():
    status="failed"
    reason=None
    try:
        if "--preflight" in sys.argv:
            select_model()
            raw=request_json("models/"+MODEL+":generateContent",{"contents":[{"parts":[{"text":"Reply with OK."}]}],"generationConfig":{"maxOutputTokens":128}})
            if not raw.get("candidates"): raise RuntimeError("Gemini preflight returned no candidates")
            print("Gemini generation preflight passed",flush=True)
        else:
            run()
        status="completed"
    except GeminiUnavailable as exc:
        status="deferred_provider_outage"
        reason=str(exc)
        LOG.append({"status":status,"reason":reason})
        print("::warning::"+reason+"; optional research deferred; production unaffected",flush=True)
    except Exception as exc:
        reason=type(exc).__name__
        raise
    finally:
        ROOT.mkdir(exist_ok=True)
        if "--preflight" not in sys.argv:
            checkpoint()
        (ROOT/("llm_preflight.json" if "--preflight" in sys.argv else "llm_latest.json")).write_text(json.dumps({"status":status,"model":MODEL,"timestamp":datetime.now(timezone.utc).isoformat(),"run_id":os.getenv("GITHUB_RUN_ID"),"run_attempt":os.getenv("GITHUB_RUN_ATTEMPT","1"),"fingerprint":FINGERPRINT,"reason":reason,"quote_at":QUOTE_AT,"completed_cycles":sum(c.get("validation_status")=="completed" for c in CYCLES),"messages":LOG,"cycles":CYCLES},indent=2))


if __name__=="__main__":
    main()
