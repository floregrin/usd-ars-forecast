"""Bounded LLM research loop. No generated code execution or production writes."""
import json, os, sqlite3, subprocess, sys, time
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
    for attempt in range(3):
        try:
            with urlopen(req,timeout=90) as response:
                return json.load(response)
        except HTTPError as exc:
            detail=exc.read().decode(errors="replace").replace(key,"[REDACTED]")
            if exc.code in (500,502,503,504) and attempt<2:
                time.sleep(15*(attempt+1))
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
MAX_CALLS = 7
MAX_INPUT_BYTES = 24000
def ask(role, context):
    global CALLS
    if CALLS >= MAX_CALLS: raise RuntimeError("Daily research call budget reached")
    CALLS += 1
    prompt = Path("agents/prompts", role + ".md").read_text()
    payload = compact(context)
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
            "generationConfig":{"responseMimeType":"application/json","maxOutputTokens":2048}}
    print("Calling agent:",role,flush=True)
    raw=request_json("models/"+MODEL+":generateContent",body)
    answer=json.loads("".join(p["text"] for p in raw["candidates"][0]["content"]["parts"] if "text" in p and not p.get("thought")))
    if not isinstance(answer,dict): raise ValueError("Expected JSON object")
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
    ROOT.mkdir(exist_ok=True)
    select_model()
    with sqlite3.connect("usd_ars.sqlite") as db:
        summary=db.execute("SELECT COUNT(*), MIN(bar_end), MAX(bar_end), MAX(first_seen) FROM quotes").fetchone()
    context={"archive":summary,"data_health":json.loads((ROOT/"data_health.json").read_text()),"now":datetime.now(timezone.utc).isoformat()}
    data=ask("data_engineer",context)
    if data.get("proceed") is not True: raise RuntimeError("Data engineer declined research: "+str(data.get("rationale")))
    subprocess.run([sys.executable,"-m","agents.boundary_diagnostics"],check=True,timeout=300)
    feedback=None
    executed=set()
    from agents.novel_experiment import run as novel_run
    for _ in range(2):
        plan=ask("quantitative_researcher",{"data":data,"reports":reports(),"feedback":feedback,"memory":memory_context()})
        selected=plan.get("tools",[])
        if not isinstance(selected,list) or not 0<=len(selected)<=1 or any(not isinstance(t,str) or t not in TOOLS for t in selected):
            raise ValueError("Invalid tool plan")
        for name in dict.fromkeys(selected):
            if name in executed:
                LOG.append({"tool":name,"status":"reused_same_run"})
                continue
            print("Executing research tool:",name,flush=True)
            subprocess.run([sys.executable,"-m","agents."+name],check=True,timeout=2400)
            executed.add(name)
            LOG.append({"tool":name,"status":"completed"})
        if plan.get("novel") is True and "novel" not in executed:
            spec=ask("research_developer",{"plan":plan,"memory":memory_context()})
            novel_run(spec)
            executed.add("novel")
        feedback=ask("model_validator",{"plan":plan,"executed_tools":sorted(executed),"reports":reports()})
        if feedback.get("revise") is not True: break
    ask("publication_manager",{"validation":feedback,"reports":reports()})
    save({"timestamp":datetime.now(timezone.utc).isoformat(),"messages":LOG,"reports":reports()})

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
        (ROOT/("llm_preflight.json" if "--preflight" in sys.argv else "llm_latest.json")).write_text(json.dumps({"status":status,"model":MODEL,"timestamp":datetime.now(timezone.utc).isoformat(),"messages":LOG},indent=2))
