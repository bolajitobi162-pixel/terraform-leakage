"""
Week 1 experiments for the Terraform leakage paper (Tobi Bolaji).

Before running:
  1. pip install "scikit-learn>=1.3" pandas numpy
  2. Edit CONFIG below so the column names match your second-generation dataset.
  3. If you still have the original 161 test repositories, put their names in
     test_repos.txt (one per line) so the paper keeps the same test set.

Run everything:        python experiments.py --all
Run one step:          python experiments.py --step models
Add file hashes first: python experiments.py --hash-files /path/to/cloned/repos

Steps (in recommended order):
  describe    provider counts, class balance, repository sizes
  dedup       Terraform files duplicated across repositories (needs file_hash)
  models      baselines + logistic regression + gradient boosting + random forest,
              with 95% confidence intervals bootstrapped by repository
  splits      random split versus grouped split, over 10 seeds
  shuffle     label-permutation sanity check, and the random severity table test
  ablation    full / no resource type / no structural features, over 10 seeds
  importance  Gini importance versus permutation importance
  severity    per-band precision/recall/F1 and accuracy by label tier

All results are written as CSV/JSON files to results/.
"""

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------
# CONFIG: change these to match your files
# --------------------------------------------------------------------------
CONFIG = {
    "data": "dataset_v2.csv",           # one row per resource (corrected design)
    "repo_col": "repo",                 # repository identifier
    "label_col": "label",               # FAILED/PASSED or 1/0
    "severity_col": "severity",         # Low/Medium/High/Critical (failed rows)
    "tier_col": "severity_tier",        # curated/keyword/default
    "failed_checks_col": "failed_checks",  # e.g. "CKV_AWS_20;CKV_AWS_57" (for shuffle test)
    "file_path_col": "file_path",       # path of the .tf file (for dedup)
    "categorical": ["resource_type", "provider"],
    "structural": ["block_chars", "num_attributes", "num_lines",
                   "num_nested_blocks", "max_brace_depth", "nesting_depth"],
    "exclude": [],                      # any other numeric columns that must not be features
    "test_repos_file": "test_repos.txt",
    "test_size": 0.2,
    "seeds": list(range(10)),
    "n_boot": 1000,
    "out_dir": "results",
    # First-generation (leaked) dataset: one row per resource-check pair.
    # Leave as None to skip the leaked half of the shuffle test.
    "leaked_data": None,                # e.g. "dataset_v1.csv"
    "leaked_check_col": "check_id",     # must use the same IDs as failed_checks_col
}

BANDS = ["Low", "Medium", "High", "Critical"]
FORBIDDEN = ("check", "severity", "label", "verdict", "cvss", "tier", "failed", "passed")
C = CONFIG


# --------------------------------------------------------------------------
# Loading, features and the leakage guard
# --------------------------------------------------------------------------
def load():
    df = pd.read_csv(C["data"])
    df[C["repo_col"]] = df[C["repo_col"]].astype(str)
    lab = df[C["label_col"]]
    if pd.api.types.is_numeric_dtype(lab):
        y = lab.astype(int).values
    else:
        y = (lab.astype(str).str.upper() == "FAILED").astype(int).values
    for c in C["categorical"]:
        if c in df:
            df[c] = df[c].fillna("unknown").astype(str)
    num = df.select_dtypes(include="number").columns
    df[num] = df[num].fillna(-1)
    return df, y


def feature_columns(df, drop=()):
    skip = {C["repo_col"], C["label_col"], C["severity_col"], C["tier_col"],
            *C["exclude"], *drop}
    numeric = [c for c in df.select_dtypes(include="number").columns if c not in skip]
    cats = [c for c in C["categorical"] if c in df and c not in skip]
    feats = numeric + cats
    guard(feats)
    return feats


def guard(feats):
    """Abort if any feature name looks label-derived (the leakage guard)."""
    bad = [f for f in feats if any(k in f.lower() for k in FORBIDDEN)]
    if bad:
        raise SystemExit(f"LEAKAGE GUARD: label-like feature(s) present: {bad}")


def build(model, feats, seed=0, min_freq=20):
    cats = [c for c in feats if c in C["categorical"] or c == C["leaked_check_col"]]
    nums = [c for c in feats if c not in cats]
    parts = []
    if cats:
        parts.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                           min_frequency=min_freq,
                                           sparse_output=False), cats))
    if nums:
        parts.append(("num", StandardScaler() if model == "lr" else "passthrough", nums))
    clf = {
        "majority": lambda: DummyClassifier(strategy="most_frequent"),
        "lr": lambda: LogisticRegression(max_iter=3000, class_weight="balanced"),
        "gb": lambda: HistGradientBoostingClassifier(random_state=seed,
                                                     class_weight="balanced"),
        "rf": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                             class_weight="balanced", n_jobs=-1,
                                             random_state=seed),
    }[model]()
    return Pipeline([("pre", ColumnTransformer(parts)), ("clf", clf)])


# --------------------------------------------------------------------------
# Splits, metrics and bootstrap
# --------------------------------------------------------------------------
def fixed_split(df):
    path = C["test_repos_file"]
    if os.path.exists(path):
        with open(path) as f:
            test_repos = set(f.read().split())
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=C["test_size"], random_state=42)
        _, te = next(gss.split(df, groups=df[C["repo_col"]]))
        test_repos = set(df.iloc[te][C["repo_col"]])
        with open(path, "w") as f:
            f.write("\n".join(sorted(test_repos)))
        print(f"Saved a new fixed test set ({len(test_repos)} repos) to {path}")
    is_test = df[C["repo_col"]].isin(test_repos).values
    return np.where(~is_test)[0], np.where(is_test)[0]


def grouped_split(df, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=C["test_size"], random_state=seed)
    return next(gss.split(df, groups=df[C["repo_col"]]))


def random_split(df, y, seed):
    idx = np.arange(len(df))
    return train_test_split(idx, test_size=C["test_size"], stratify=y, random_state=seed)


def scores(y_true, pred, proba=None):
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
    }
    if proba is not None and len(np.unique(y_true)) > 1:
        out["auc"] = roc_auc_score(y_true, proba)
    return out


def fit_eval(pipe, df, y, tr, te, feats):
    pipe.fit(df.iloc[tr][feats], y[tr])
    X = df.iloc[te][feats]
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X)[:, 1] if hasattr(pipe, "predict_proba") else None
    return pred, proba


def bootstrap_ci(y_true, pred, proba, groups, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    by_group = {g: np.where(groups == g)[0] for g in uniq}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_group[g] for g in pick])
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append([accuracy_score(y_true[idx], pred[idx]),
                      f1_score(y_true[idx], pred[idx]),
                      roc_auc_score(y_true[idx], proba[idx])])
    arr = np.array(stats)
    out = {}
    for i, m in enumerate(["accuracy", "f1", "auc"]):
        out[f"{m}_ci_low"], out[f"{m}_ci_high"] = np.percentile(arr[:, i], [2.5, 97.5])
    return out


def save(obj, name):
    os.makedirs(C["out_dir"], exist_ok=True)
    path = os.path.join(C["out_dir"], name)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(path, index=False)
    else:
        with open(path, "w") as f:
            json.dump(obj, f, indent=2, default=float)
    print(f"  -> {path}")


def summarise(rows, by):
    df = pd.DataFrame(rows)
    metrics = [c for c in df.columns if c not in by + ["seed"]]
    agg = df.groupby(by)[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return df, agg.reset_index()


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------
def step_describe(df, y):
    print("\n[describe]")
    info = {
        "rows": len(df),
        "repositories": int(df[C["repo_col"]].nunique()),
        "failed_share": float(y.mean()),
        "largest_repo_share": float(df[C["repo_col"]].value_counts(normalize=True).iloc[0]),
    }
    if "provider" in df:
        info["provider_counts"] = df["provider"].value_counts().to_dict()
        info["provider_share"] = df["provider"].value_counts(normalize=True).round(4).to_dict()
    tr, te = fixed_split(df)
    info["train_repos"] = int(df.iloc[tr][C["repo_col"]].nunique())
    info["test_repos"] = int(df.iloc[te][C["repo_col"]].nunique())
    info["train_rows"], info["test_rows"] = len(tr), len(te)
    info["features_used"] = feature_columns(df)
    print(json.dumps({k: v for k, v in info.items() if k != "features_used"}, indent=2, default=float))
    save(info, "describe.json")


def step_dedup(df, y):
    print("\n[dedup]")
    if "file_hash" not in df:
        print("  No file_hash column. Run: python experiments.py --hash-files /path/to/repos")
        return
    repos_per_hash = df.groupby("file_hash")[C["repo_col"]].nunique()
    shared = set(repos_per_hash[repos_per_hash > 1].index)
    tr, te = fixed_split(df)
    train_hashes = set(df.iloc[tr]["file_hash"])
    test = df.iloc[te]
    crossing = test["file_hash"].isin(train_hashes)
    info = {
        "unique_files": int(df["file_hash"].nunique()),
        "files_in_multiple_repos": len(shared),
        "rows_in_shared_files": int(df["file_hash"].isin(shared).sum()),
        "test_rows_whose_file_also_in_train": int(crossing.sum()),
        "test_share_crossing": float(crossing.mean()),
    }
    print(json.dumps(info, indent=2))
    save(info, "dedup.json")
    if crossing.any():
        keep = np.ones(len(df), bool)
        keep[te[crossing.values]] = False
        df[keep].to_csv(C["data"].replace(".csv", "_dedup.csv"), index=False)
        print("  Wrote a deduplicated copy (crossing test rows removed). "
              "Consider pointing CONFIG['data'] at it and rerunning.")


def step_models(df, y):
    print("\n[models] fixed grouped split")
    tr, te = fixed_split(df)
    feats = feature_columns(df)
    configs = [
        ("majority baseline", "majority", feats),
        ("resource type only", "rf", ["resource_type"]),
        ("resource type + provider", "rf", ["resource_type", "provider"]),
        ("logistic regression", "lr", feats),
        ("gradient boosting", "gb", feats),
        ("random forest", "rf", feats),
    ]
    groups = df.iloc[te][C["repo_col"]].values
    rows = []
    for name, model, f in configs:
        f = [c for c in f if c in df]
        pred, proba = fit_eval(build(model, f), df, y, tr, te, f)
        r = {"model": name, **scores(y[te], pred, proba)}
        if proba is not None and model != "majority":
            r.update(bootstrap_ci(y[te], pred, proba, groups, C["n_boot"]))
        rows.append(r)
        print(f"  {name:28s} acc={r['accuracy']:.3f} f1={r['f1']:.3f} auc={r.get('auc', float('nan')):.3f}")
    save(pd.DataFrame(rows), "models.csv")


def step_splits(df, y):
    print("\n[splits] random versus grouped, random forest")
    feats = feature_columns(df)
    rows = []
    for s in C["seeds"]:
        for kind, (tr, te) in [("random", random_split(df, y, s)),
                               ("grouped", grouped_split(df, s))]:
            pred, proba = fit_eval(build("rf", feats, s), df, y, tr, te, feats)
            rows.append({"split": kind, "seed": s, **scores(y[te], pred, proba)})
        print(f"  seed {s} done")
    raw, agg = summarise(rows, ["split"])
    print(agg.to_string(index=False))
    save(raw, "splits_raw.csv")
    save(agg, "splits_summary.csv")


def step_shuffle(df, y):
    print("\n[shuffle]")
    feats = feature_columns(df)
    tr, te = fixed_split(df)
    rows = []

    # A. Sanity check: permute training labels; a genuine model should fall to chance.
    for s in C["seeds"][:5]:
        rng = np.random.default_rng(s)
        y_perm = y.copy()
        y_perm[tr] = rng.permutation(y[tr])
        pipe = build("rf", feats, s)
        pipe.fit(df.iloc[tr][feats], y_perm[tr])
        pred = pipe.predict(df.iloc[te][feats])
        rows.append({"test": "binary, permuted labels", "seed": s,
                     "accuracy": accuracy_score(y[te], pred)})

    # B. Random severity table: give every check a random band and rebuild labels.
    #    A model that reads the check ID keeps scoring ~1.00 (it learns the table);
    #    a configuration-based model cannot, because the new bands mean nothing.
    fc = C["failed_checks_col"]
    if C["leaked_data"] and os.path.exists(C["leaked_data"]) and fc in df:
        leaked = pd.read_csv(C["leaked_data"])
        ck = C["leaked_check_col"]
        leaked[ck] = leaked[ck].astype(str)
        for c in C["categorical"]:
            if c in leaked:
                leaked[c] = leaked[c].fillna("unknown").astype(str)
        checks = leaked[ck].unique()
        lfeats = [c for c in [ck, *C["categorical"]] if c in leaked]
        failed = df[y == 1].copy()
        cfeats = feature_columns(failed)
        ftr, fte = fixed_split(failed)
        for s in C["seeds"][:5]:
            rng = np.random.default_rng(100 + s)
            table = dict(zip(checks, rng.choice(BANDS, size=len(checks))))

            ly = leaked[ck].map(table).values
            if C["repo_col"] in leaked:
                ltr, lte = grouped_split(leaked, s)
            else:
                ltr, lte = train_test_split(np.arange(len(leaked)), test_size=0.2, random_state=s)
            lp = build("rf", lfeats, s, min_freq=None)
            lp.fit(leaked.iloc[ltr][lfeats], ly[ltr])
            rows.append({"test": "severity, random table, LEAKED model", "seed": s,
                         "accuracy": accuracy_score(ly[lte], lp.predict(leaked.iloc[lte][lfeats]))})

            def worst(cell):
                ids = [table[c] for c in str(cell).split(";") if c in table]
                return max(ids, key=BANDS.index) if ids else None
            cy = failed[fc].map(worst).values
            ok_tr = ftr[pd.notna(cy[ftr])]
            ok_te = fte[pd.notna(cy[fte])]
            cp = build("rf", cfeats, s)
            cp.fit(failed.iloc[ok_tr][cfeats], cy[ok_tr])
            rows.append({"test": "severity, random table, CORRECTED model", "seed": s,
                         "accuracy": accuracy_score(cy[ok_te], cp.predict(failed.iloc[ok_te][cfeats]))})
            print(f"  seed {s} done")
    else:
        print("  Skipping the random severity table test: set CONFIG['leaked_data'] "
              "and make sure the failed_checks column exists.")

    raw, agg = summarise(rows, ["test"])
    print(agg.to_string(index=False))
    save(raw, "shuffle_raw.csv")
    save(agg, "shuffle_summary.csv")


def step_ablation(df, y):
    print("\n[ablation] grouped split over seeds")
    full = feature_columns(df)
    structural = [c for c in C["structural"] if c in full]
    variants = {
        "full": full,
        "no resource type": [c for c in full if c != "resource_type"],
        "no structural": [c for c in full if c not in structural],
    }
    rows = []
    for s in C["seeds"]:
        tr, te = grouped_split(df, s)
        for name, f in variants.items():
            pipe = build("rf", f, s)
            pipe.fit(df.iloc[tr][f], y[tr])
            train_f1 = f1_score(y[tr], pipe.predict(df.iloc[tr][f]))
            pred = pipe.predict(df.iloc[te][f])
            proba = pipe.predict_proba(df.iloc[te][f])[:, 1]
            r = {"variant": name, "seed": s, **scores(y[te], pred, proba)}
            r["generalisation_gap_f1"] = train_f1 - r["f1"]
            rows.append(r)
        print(f"  seed {s} done")
    raw, agg = summarise(rows, ["variant"])
    print(agg.to_string(index=False))
    save(raw, "ablation_raw.csv")
    save(agg, "ablation_summary.csv")


def step_importance(df, y):
    print("\n[importance] Gini versus permutation, fixed split")
    tr, te = fixed_split(df)
    feats = feature_columns(df)
    pipe = build("rf", feats)
    pipe.fit(df.iloc[tr][feats], y[tr])
    gini = pd.DataFrame({
        "feature": pipe.named_steps["pre"].get_feature_names_out(),
        "gini_importance": pipe.named_steps["clf"].feature_importances_,
    }).sort_values("gini_importance", ascending=False)
    perm = permutation_importance(pipe, df.iloc[te][feats], y[te], scoring="f1",
                                  n_repeats=5, random_state=0, n_jobs=-1)
    perm_df = pd.DataFrame({
        "feature": feats,
        "perm_importance_mean": perm.importances_mean,
        "perm_importance_std": perm.importances_std,
    }).sort_values("perm_importance_mean", ascending=False)
    print("  Top 10 Gini:\n", gini.head(10).to_string(index=False))
    print("  Top 10 permutation (test F1 drop):\n", perm_df.head(10).to_string(index=False))
    save(gini, "importance_gini.csv")
    save(perm_df, "importance_permutation.csv")


def step_severity(df, y):
    print("\n[severity] failed resources only, fixed split")
    failed = df[y == 1].copy()
    failed = failed[failed[C["severity_col"]].isin(BANDS)]
    sy = failed[C["severity_col"]].values
    feats = feature_columns(failed)
    tr, te = fixed_split(failed)
    pipe = build("rf", feats)
    pipe.fit(failed.iloc[tr][feats], sy[tr])
    pred = pipe.predict(failed.iloc[te][feats])
    report = classification_report(sy[te], pred, labels=BANDS, output_dict=True, zero_division=0)
    print(classification_report(sy[te], pred, labels=BANDS, zero_division=0))
    out = {"overall_accuracy": accuracy_score(sy[te], pred), "per_band": report}
    if C["tier_col"] in failed:
        tiers = failed.iloc[te][C["tier_col"]].values
        out["accuracy_by_tier"] = {
            str(t): {"accuracy": accuracy_score(sy[te][tiers == t], pred[tiers == t]),
                     "n": int((tiers == t).sum())}
            for t in np.unique(tiers)
        }
        print("  Accuracy by tier:", json.dumps(out["accuracy_by_tier"], indent=2, default=float))
    save(out, "severity.json")


def hash_files(root):
    """Add a file_hash column (whitespace-normalised SHA-256 of each .tf file)."""
    df = pd.read_csv(C["data"])
    cache = {}

    def h(p):
        if p not in cache:
            try:
                with open(os.path.join(root, str(p)), encoding="utf-8", errors="ignore") as f:
                    lines = [ln.rstrip() for ln in f if ln.strip()]
                cache[p] = hashlib.sha256("\n".join(lines).encode()).hexdigest()
            except OSError:
                cache[p] = None
        return cache[p]

    df["file_hash"] = df[C["file_path_col"]].map(h)
    missing = df["file_hash"].isna().sum()
    df.to_csv(C["data"], index=False)
    print(f"Added file_hash to {C['data']} ({missing} rows had unreadable paths)")


STEPS = {
    "describe": step_describe, "dedup": step_dedup, "models": step_models,
    "splits": step_splits, "shuffle": step_shuffle, "ablation": step_ablation,
    "importance": step_importance, "severity": step_severity,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=STEPS.keys())
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--hash-files", metavar="REPOS_ROOT")
    args = ap.parse_args()

    if args.hash_files:
        hash_files(args.hash_files)
    elif args.all or args.step:
        data, labels = load()
        for name in (STEPS if args.all else [args.step]):
            STEPS[name](data, labels)
    else:
        ap.print_help()
