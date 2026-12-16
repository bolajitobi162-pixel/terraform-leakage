import os, json, time, csv, urllib.request
from concurrent.futures import ThreadPoolExecutor
home=os.path.expanduser("~")
tok=None
for ln in open(home+"/mnt/Src/extensions/secert.env.txt"):
    ln=ln.replace("\r","").strip()
    if ln.startswith("GITHUB_TOKEN="):
        tok=ln.split("=",1)[1].strip().strip('"').strip("'")
OUT=home+"/mnt/Src/extensions/data/repo_dates.csv"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
import pandas as pd
repos=sorted(pd.read_csv(home+"/mnt/Src/feature_dataset/dataset_features.csv",usecols=["repo"])["repo"].astype(str).unique())
done={}
if os.path.exists(OUT):
    for r in csv.DictReader(open(OUT)): done[r["repo"]]=r["date"]
todo=[r for r in repos if r not in done]
hdr={"Authorization":f"Bearer {tok}","Accept":"application/vnd.github+json","User-Agent":"ext-dates"}
START=time.time(); BUDGET=90
def fetch(repo):
    try:
        req=urllib.request.Request(f"https://api.github.com/repos/{repo}",headers=hdr)
        with urllib.request.urlopen(req,timeout=15) as r:
            d=json.load(r); return repo,(d.get("pushed_at") or d.get("created_at") or "")
    except Exception: return repo,""
got=0
with open(OUT,"a",newline="") as f:
    w=csv.writer(f)
    if not done: w.writerow(["repo","date"])
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs=[ex.submit(fetch,r) for r in todo if (time.time()-START)<BUDGET]
        for fu in futs:
            repo,date=fu.result()
            if date: w.writerow([repo,date]); got+=1
total=len(done)+got
print(f"fetched_this_call={got} total_dates={total}/{len(repos)}")
