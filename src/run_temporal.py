import os,sys,json,time,numpy as np,pandas as pd
EXP=os.path.expanduser("~/mnt/Src/extensions/experiments"); sys.path.insert(0,EXP)
import ext_common as ec
DS=os.path.expanduser("~/mnt/Src/feature_dataset/dataset_features.csv")
RD=os.path.expanduser("~/mnt/Src/extensions/data/repo_dates.csv")
RES=os.path.expanduser("~/mnt/Src/extensions/results")
CK=os.path.expanduser("~/temporal_ckpt.json")
ck=json.load(open(CK)) if os.path.exists(CK) else {}
def save(): json.dump(ck,open(CK,"w"))
df=ec.load_dataset(DS); feat=ec.feature_columns(df)
rd=pd.read_csv(RD); df=df.merge(rd,on="repo",how="left")
df["date"]=pd.to_datetime(df["date"],errors="coerce",utc=True); df=df.dropna(subset=["date"])
repo_dates=df.groupby("repo")["date"].min(); cutoff=repo_dates.quantile(0.8)
trn=repo_dates[repo_dates<=cutoff].index; tst=repo_dates[repo_dates>cutoff].index
tr=df[df["repo"].isin(trn)].copy(); te=df[df["repo"].isin(tst)].copy()
def fit_eval(tr,te,cols,lc="label"):
    Xtr,ytr=ec.make_xy(tr,cols,lc); Xte,yte=ec.make_xy(te,cols,lc)
    m=ec.build_model(cols,seed=0); m.fit(Xtr,ytr); return yte.values,m.predict(Xte)
def fastci(te,yt,yp,nb=300):
    w=pd.DataFrame({"r":te["repo"].values,"c":(np.asarray(yt)==np.asarray(yp)).astype(float)})
    groups={g:v["c"].values for g,v in w.groupby("r")}; keys=list(groups)
    rng=np.random.default_rng(0); accs=[]
    for _ in range(nb):
        pick=rng.choice(len(keys),len(keys),replace=True)
        arr=np.concatenate([groups[keys[i]] for i in pick]); accs.append(arr.mean())
    return float(np.percentile(accs,2.5)),float(np.percentile(accs,97.5))
START=time.time()
if "temporal" not in ck:
    yt,yp=fit_eval(tr,te,feat); acc=ec.accuracy(yt,yp); lo,hi=fastci(te,yt,yp)
    ck["temporal"]={"train_repos":int(len(trn)),"test_repos":int(len(tst)),
        "accuracy":round(acc,4),"ci_low":round(lo,4),"ci_high":round(hi,4),
        "cutoff_date":str(cutoff.date())}; save()
if "grouped" not in ck and time.time()-START<80:
    gtr,gte=ec.grouped_split(df,test_size=len(tst)/df["repo"].nunique(),seed=0)
    yt,yp=fit_eval(gtr,gte,feat); ck["grouped"]={"test_repos":int(gte["repo"].nunique()),
        "accuracy":round(ec.accuracy(yt,yp),4)}; save()
if "temporal" in ck and "grouped" in ck:
    os.makedirs(RES,exist_ok=True)
    pd.DataFrame([{"split":"temporal",**ck["temporal"]},
                  {"split":"grouped_random","accuracy":ck["grouped"]["accuracy"],
                   "test_repos":ck["grouped"]["test_repos"]}]).to_csv(RES+"/ext_temporal.csv",index=False)
    print("DONE"); print(json.dumps(ck,indent=2))
else:
    print("partial:",list(ck))
