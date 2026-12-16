import os, re, csv, random
import pandas as pd
home=os.path.expanduser("~")
CL=home+"/clones"
test=pd.read_csv(home+"/mnt/Src/feature_dataset/test.csv", usecols=["repo","file_path","resource"])
N_TARGET=800
def extract_block(path, addr):
    rtype,_,rname=addr.partition(".")
    try: text=open(path,encoding="utf-8",errors="ignore").read()
    except OSError: return None
    m=re.search(rf'resource\s+"{re.escape(rtype)}"\s+"{re.escape(rname)}"\s*\{{', text)
    if not m: return None
    i=m.end()-1; depth=0; j=i
    while j<len(text):
        if text[j]=="{": depth+=1
        elif text[j]=="}":
            depth-=1
            if depth==0: return text[m.start():j+1]
        j+=1
    return None
rows=test.sample(frac=1.0, random_state=42).reset_index(drop=True)  # shuffle
out=[]; tried=0; miss=0
for _,r in rows.iterrows():
    if len(out)>=N_TARGET: break
    tried+=1
    cl=os.path.join(CL, str(r["repo"]).replace("/","__"))
    if not os.path.isdir(cl): miss+=1; continue
    fp=os.path.join(cl, str(r["file_path"]).lstrip("/\\"))
    blk=extract_block(fp, r["resource"])
    if not blk: miss+=1; continue
    out.append((r["repo"], r["file_path"], r["resource"], blk[:6000]))
OUT=home+"/mnt/Src/extensions/data/llm_sample_blocks.csv"
with open(OUT,"w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["repo","file_path","resource","block"]); w.writerows(out)
print(f"sampled={len(out)} tried={tried} missed={miss}  -> {OUT}")
