import json, os, csv
home=os.path.expanduser("~")
DS=home+"/mnt/Src/feature_dataset/dataset_features.csv"
OUT=home+"/mnt/Src/extensions/data/tfsec_labels.csv"
TRES=home+"/trivy_out"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
def norm(p): return str(p).replace("\\","/").lstrip("./").lstrip("/")
# load failed sets per repo dir name
cache={}
for fn in os.listdir(TRES):
    if fn.endswith(".json"):
        try: pairs=json.load(open(os.path.join(TRES,fn)))
        except: pairs=[]
        cache[fn[:-5]]={(norm(t),r) for t,r in pairs}
import pandas as pd
df=pd.read_csv(DS, usecols=["repo","file_path","resource","label"])
rows=[]; matched=0; failed=0; scanned_rows=0
for repo, sub in df.groupby("repo"):
    key=str(repo).replace("/","__")
    if key not in cache:   # repo not scanned (unclonable) -> skip
        continue
    fset=cache[key]
    for _,r in sub.iterrows():
        k=(norm(r["file_path"]), r["resource"])
        lab="FAILED" if k in fset else "PASSED"
        rows.append((repo, r["file_path"], r["resource"], lab))
        scanned_rows+=1
        if lab=="FAILED": failed+=1
with open(OUT,"w",newline="") as f:
    w=csv.writer(f); w.writerow(["repo","file_path","resource","tfsec_label"]); w.writerows(rows)
print(f"repos_scanned={len(cache)}  dataset_rows_covered={scanned_rows}/{len(df)}")
print(f"trivy_FAILED={failed} ({failed/scanned_rows:.1%})")
empties=sum(1 for v in cache.values() if not v)
print(f"repos_with_zero_trivy_findings={empties}/{len(cache)}")
