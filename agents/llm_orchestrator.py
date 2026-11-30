"""Bounded LLM research loop. No generated code execution or production writes."""
import json, os, sqlite3, subprocess, sys
from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime, timezone

ROOT = Path("research")
TOOLS = {"window_research", "champion_research", "continuous_review"}
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
LOG = []
def ask(role, context):
    prompt = Path("agents/prompts", role + ".md").read_text()
    body = {"systemInstruction":{"parts":[{"text":prompt}]},
            "contents":[{"parts":[{"text":json.dumps(context, default=str)}]}],
            "generationConfig":{"responseMimeType":"application/json","maxOutputTokens":2048}}
    req = Request("https://generativelanguage.googleapis.com/v1beta/models/"+MODEL+":generateContent",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json","x-goog-api-key":os.environ["GEMINI_API_KEY"]})
    with urlopen(req, timeout=90) as response:
        raw=json.load(response)
    answer=json.loads("".join(p["text"] for p in raw["candidates"][0]["content"]["parts"] if "text" in p and not p.get("thought")))
    if not isinstance(answer,dict): raise ValueError("Expected JSON object")
    LOG.append({"role":role,"response":answer,"usage":raw.get("usageMetadata",{})})
    return answer

def reports():
    result={}
    for p in sorted(ROOT.glob("*.json")):
        if p.name != "llm_latest.json":
            raw=json.loads(p.read_text())
            if isinstance(raw,dict) and isinstance(raw.get("horizons"),dict):
                raw={**raw,"horizons":{h:{k:v for k,v in x.items() if k not in {"review","rows","predictions"}} if isinstance(x,dict) else x for h,x in raw["horizons"].items()}}
            result[p.name]=raw
    return result

def run():
    ROOT.mkdir(exist_ok=True)
    with sqlite3.connect("usd_ars.sqlite") as db:
        summary=db.execute("SELECT COUNT(*), MIN(bar_end), MAX(bar_end), MAX(first_seen) FROM quotes").fetchone()
    context={"archive":summary,"now":datetime.now(timezone.utc).isoformat()}
    data=ask("data_engineer",context)
    if data.get("proceed") is not True: return
    feedback=None
    for _ in range(2):
        plan=ask("quantitative_researcher",{"data":data,"reports":reports(),"feedback":feedback})
        selected=plan.get("tools",[])
        if not isinstance(selected,list) or not 1<=len(selected)<=2 or any(not isinstance(t,str) or t not in TOOLS for t in selected):
            raise ValueError("Invalid tool plan")
        for name in dict.fromkeys(selected):
            subprocess.run([sys.executable,"-m","agents."+name],check=True,timeout=2400)
            LOG.append({"tool":name,"status":"completed"})
        feedback=ask("model_validator",{"plan":plan,"reports":reports()})
        if feedback.get("revise") is not True: break
    ask("publication_manager",{"validation":feedback,"reports":reports()})

if __name__=="__main__":
    status="failed"
    try:
        run()
        status="completed"
    finally:
        ROOT.mkdir(exist_ok=True)
        (ROOT/"llm_latest.json").write_text(json.dumps({"status":status,"model":MODEL,"timestamp":datetime.now(timezone.utc).isoformat(),"messages":LOG},indent=2))
