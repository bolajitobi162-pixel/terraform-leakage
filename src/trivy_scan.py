import json, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
CLONES=os.path.expanduser("~/clones")
OUT=os.path.expanduser("~/trivy_out"); os.makedirs(OUT, exist_ok=True)
TRIVY=os.path.expanduser("~/bin/trivy")
WORKERS=6; DEADLINE=time.time()+60
def norm(p): return str(p).replace("\\","/").lstrip("./").lstrip("/")
def scan(d):
    repo_dir=os.path.join(CLONES,d)
    try:
        p=subprocess.run([TRIVY,"config","--quiet","--misconfig-scanners","terraform",
                          "--format","json",repo_dir],capture_output=True,text=True,timeout=35)
        data=json.loads(p.stdout) if p.stdout.strip() else {}
    except Exception:
        data={}
    failed=[]
    for r in (data.get("Results") or []):
        if r.get("Type")!="terraform": continue
        tgt=norm(r.get("Target"))
        for m in (r.get("Misconfigurations") or []):
            if m.get("Status")=="FAIL":
                res=(m.get("CauseMetadata") or {}).get("Resource")
                if res: failed.append([tgt,res])
    json.dump(failed, open(os.path.join(OUT,d+".json"),"w"))
repos=[d for d in os.listdir(CLONES) if os.path.isdir(os.path.join(CLONES,d)) and not d.startswith(".")]
todo=[d for d in repos if not os.path.exists(os.path.join(OUT,d+".json"))]
i=0
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    while i<len(todo) and time.time()<DEADLINE:
        chunk=todo[i:i+WORKERS]; i+=WORKERS
        list(ex.map(scan, chunk))
done=sum(1 for d in repos if os.path.exists(os.path.join(OUT,d+".json")))
print(f"processed_this_call={i} total_done={done}/{len(repos)}")
