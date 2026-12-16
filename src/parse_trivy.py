import json,os,sys
out=sys.argv[1]
try: data=json.load(sys.stdin)
except: data={}
failed=[]
for r in (data.get("Results") or []):
    if r.get("Type")!="terraform": continue
    t=str(r.get("Target")).replace("\\","/").lstrip("./").lstrip("/")
    for m in (r.get("Misconfigurations") or []):
        if m.get("Status")=="FAIL":
            res=(m.get("CauseMetadata") or {}).get("Resource")
            if res: failed.append([t,res])
tmp=out+".tmp"; json.dump(failed,open(tmp,"w")); os.replace(tmp,out)
