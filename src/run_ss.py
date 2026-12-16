import os, sys, json, time, numpy as np, pandas as pd
EXP=os.path.expanduser("~/mnt/Src/extensions/experiments"); sys.path.insert(0,EXP)
import ext_common as ec
DS=os.path.expanduser("~/mnt/Src/feature_dataset/dataset_features.csv")
TF=os.path.expanduser("~/mnt/Src/extensions/data/tfsec_labels.csv")
CKPT=os.path.expanduser("~/ss_ckpt.json")
RESULTS=os.path.expanduser("~/mnt/Src/extensions/results")
START=time.time(); BUDGET=85
ck=json.load(open(CKPT)) if os.path.exists(CKPT) else {}
def save(): json.dump(ck, open(CKPT,"w"))

df=ec.load_dataset(DS)
tf=pd.read_csv(TF)
df=df.merge(tf[["repo","file_path","resource","tfsec_label"]], on=["repo","file_path","resource"], how="inner")
feat=ec.feature_columns(df, extra_exclude=["tfsec_label"])
# fixed split by test.csv repos
testrepos=set(pd.read_csv(EXP+"/../data/test.csv", usecols=["repo"])["repo"])
train_df=df[~df["repo"].isin(testrepos)].copy(); test_df=df[df["repo"].isin(testrepos)].copy()

# cheap stats once
if "kappa" not in ck:
    c=(df["label"].astype(str).str.upper()=="FAILED").astype(int)
    t=(df["tfsec_label"].astype(str).str.upper()=="FAILED").astype(int)
    po=float(np.mean(c==t)); pe=float(c.mean()*t.mean()+(1-c.mean())*(1-t.mean()))
    ck["kappa"]=round((po-pe)/(1-pe),4); ck["raw_agreement"]=round(po,4)
    ck["checkov_fail"]=round(float(c.mean()),4); ck["trivy_fail"]=round(float(t.mean()),4)
    ck["n_rows"]=int(len(df)); ck["n_test"]=int(len(test_df)); save()

def train_acc(cols, labelcol, shuffle=False):
    Xtr,ytr=ec.make_xy(train_df,cols,labelcol)
    Xte,yte=ec.make_xy(test_df,cols,labelcol)
    if shuffle:
        ytr=pd.Series(np.random.default_rng(0).permutation(ytr.values),index=ytr.index)
    m=ec.build_model(cols,seed=0); m.fit(Xtr,ytr)
    return round(ec.accuracy(yte.values, m.predict(Xte)),4)

struct=[c for c in ["block_chars","num_lines","num_attributes","num_nested_blocks","max_brace_depth","num_tag_pairs"] if c in feat]
units=[]
for lc,name in [("label","checkov"),("tfsec_label","trivy")]:
    units+=[(f"{name}_full",lc,feat,False),
            (f"{name}_no_rt",lc,[c for c in feat if c!="resource_type"],False),
            (f"{name}_no_struct",lc,[c for c in feat if c not in struct],False),
            (f"{name}_shuffle",lc,feat,True)]
# cheap baselines
for lc,name in [("label","checkov"),("tfsec_label","trivy")]:
    key=f"{name}_rtbase"
    if key not in ck:
        base=ec.resource_type_baseline_pred(train_df,test_df,lc)
        yte=(test_df[lc].astype(str).str.upper()=="FAILED").astype(int).values
        ck[key]=round(ec.accuracy(yte,base),4); save()

ran=0
for key,lc,cols,sh in units:
    if key in ck: continue
    if time.time()-START>BUDGET: break
    ck[key]=train_acc(cols,lc,sh); save(); ran+=1
remaining=[k for k,_,_,_ in units if k not in ck]
print("ran_this_call=",ran,"remaining=",remaining)
if not remaining:
    rows=[]
    for name in ["checkov","trivy"]:
        rows.append({"labels":name,"model_acc":ck[f"{name}_full"],
                     "resource_type_acc":ck[f"{name}_rtbase"],
                     "shuffle_acc":ck[f"{name}_shuffle"],
                     "abl_full":ck[f"{name}_full"],"abl_no_resource_type":ck[f"{name}_no_rt"],
                     "abl_no_structural":ck[f"{name}_no_struct"]})
    os.makedirs(RESULTS,exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS+"/ext_second_scanner.csv",index=False)
    meta={k:ck[k] for k in ["kappa","raw_agreement","checkov_fail","trivy_fail","n_rows","n_test"]}
    json.dump(meta, open(RESULTS+"/ext_second_scanner_meta.json","w"), indent=2)
    print("DONE. kappa",ck["kappa"],"raw_agree",ck["raw_agreement"])
    print(pd.DataFrame(rows).to_string(index=False))
