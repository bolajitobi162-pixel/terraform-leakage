import os, csv, json, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
UP="/mnt/user-data/uploads/Src/extensions"
KEYFILE=UP+"/secert.env.txt"
BLOCKS=UP+"/data/llm_sample_blocks.csv"
OUT="/mnt/user-data/outputs/llm_predictions.csv"
MODEL="gemini-3.5-flash-lite"
key=None
for ln in open(KEYFILE):
    ln=ln.replace("\r","").strip()
    if ln.startswith("GEMINI_API_KEY="): key=ln.split("=",1)[1].strip()
URL=f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={key}"
PROMPT=("You are a cloud security reviewer. Decide whether the following Terraform "
"resource block contains at least one security misconfiguration that a policy scanner "
"such as Checkov would flag (for example public exposure, missing encryption, missing "
"logging, over-broad permissions, or a hard-coded secret).\nAnswer with exactly one word: "
"FAIL if it has at least one such issue, or PASS if it does not.\n\nTerraform block:\n```\n{block}\n```\nAnswer:")
rows=list(csv.DictReader(open(BLOCKS)))
done=set()
if os.path.exists(OUT):
    for r in csv.DictReader(open(OUT)): done.add((r["repo"],r["file_path"],r["resource"]))
todo=[r for r in rows if (r["repo"],r["file_path"],r["resource"]) not in done]
def call(block):
    body=json.dumps({"contents":[{"parts":[{"text":PROMPT.format(block=block[:6000])}]}],
                     "generationConfig":{"maxOutputTokens":10,"temperature":0}}).encode()
    for attempt in range(5):
        try:
            req=urllib.request.Request(URL,data=body,headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=40) as r:
                d=json.load(r)
            t="".join(p.get("text","") for p in d["candidates"][0]["content"]["parts"])
            return 1 if "FAIL" in t.upper() else 0
        except urllib.error.HTTPError as e:
            if e.code in (429,503,500): time.sleep(2*(attempt+1)+1); continue
            return None
        except Exception:
            time.sleep(2); continue
    return None
START=time.time(); BUDGET=480; got=0; fails=0
f=open(OUT,"a",newline=""); w=csv.writer(f)
if not done: w.writerow(["repo","file_path","resource","llm_pred"])
with ThreadPoolExecutor(max_workers=8) as ex:
    futs={}
    it=iter(todo)
    for _ in range(min(16,len(todo))):
        try: r=next(it); futs[ex.submit(call,r["block"])]=r
        except StopIteration: break
    while futs:
        for fu in as_completed(list(futs)):
            r=futs.pop(fu); pred=fu.result()
            if pred is None: fails+=1
            else:
                w.writerow([r["repo"],r["file_path"],r["resource"],pred]); got+=1
                if got%50==0: f.flush()
            if time.time()-START<BUDGET:
                try: nr=next(it); futs[ex.submit(call,nr["block"])]=nr
                except StopIteration: pass
            break
        if time.time()-START>=BUDGET:
            for fu in as_completed(list(futs)):
                r=futs.pop(fu); pred=fu.result()
                if pred is None: fails+=1
                else: w.writerow([r["repo"],r["file_path"],r["resource"],pred]); got+=1
            break
f.close()
total=len(done)+got
print(f"ok_this_call={got} errors={fails} total_cached={total}/{len(rows)}")
