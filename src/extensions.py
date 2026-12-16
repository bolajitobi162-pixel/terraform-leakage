"""
extensions.py
Extension experiments for the paper, options 1 to 4.

Run from the experiments folder, like experiments.py:

    python extensions.py --step temporal        # option 2
    python extensions.py --step disagreement     # option 3
    python extensions.py --step second_scanner   # option 1 (needs data/tfsec_labels.csv)
    python extensions.py --step llm              # option 4 (needs data/llm_predictions.csv)

Prerequisites:
  option 1: run build_tfsec_labels.py first to produce data/tfsec_labels.csv
  option 2: a per-repository date, either a column in the dataset or data/repo_dates.csv
  option 4: run llm_predict.py first to produce data/llm_predictions.csv

Results are written to results/ as CSV, one file per step.
"""

import argparse
import os
import numpy as np
import pandas as pd

import ext_common as ec

DATA = os.environ.get("DATASET", "../data/dataset_features.csv")
RESULTS = "../results"
SEEDS = list(range(10))


def _ensure_results():
    os.makedirs(RESULTS, exist_ok=True)


def _fixed_split(df):
    """Use the released fixed split (data/test.csv) when present, so the
    extensions report on the same held-out repositories as the main paper.
    Falls back to a grouped shuffle split."""
    test_path = "../data/test.csv"
    if os.path.exists(test_path):
        test_repos = set(pd.read_csv(test_path, usecols=["repo"])["repo"])
        test_df = df[df["repo"].isin(test_repos)].copy()
        train_df = df[~df["repo"].isin(test_repos)].copy()
        if len(test_df) and len(train_df):
            return train_df, test_df
    return ec.grouped_split(df, seed=0)


def _train_eval(train_df, test_df, feat_cols, label_col="label", seed=0):
    """Fit the RF on train, return predictions and true labels on test."""
    Xtr, ytr = ec.make_xy(train_df, feat_cols, label_col)
    Xte, yte = ec.make_xy(test_df, feat_cols, label_col)
    model = ec.build_model(feat_cols, seed=seed)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    return yte.values, pred, model


# --------------------------------------------------------------------------
# Option 2: temporal validation (train on the past, test on the future)
# --------------------------------------------------------------------------
def step_temporal(args):
    df = ec.load_dataset(DATA)
    feat = ec.feature_columns(df)

    # Attach a per-repository date.
    date_col = args.date_col
    if date_col not in df.columns:
        dates_path = "../data/repo_dates.csv"
        if not os.path.exists(dates_path):
            raise SystemExit(
                f"No '{date_col}' column and no {dates_path}. "
                f"Create data/repo_dates.csv with columns repo,date "
                f"(see build_repo_dates.py), or pass --date-col."
            )
        rd = pd.read_csv(dates_path)
        df = df.merge(rd, on="repo", how="left")
        date_col = "date"
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])

    # Split at a cut-off quantile of repository dates.
    repo_dates = df.groupby("repo")[date_col].min()
    cutoff = repo_dates.quantile(args.cutoff)
    train_repos = repo_dates[repo_dates <= cutoff].index
    test_repos = repo_dates[repo_dates > cutoff].index
    train_df = df[df["repo"].isin(train_repos)].copy()
    test_df = df[df["repo"].isin(test_repos)].copy()

    yte, pred, _ = _train_eval(train_df, test_df, feat)
    acc = ec.accuracy(yte, pred)
    lo, hi = ec.bootstrap_ci(test_df, yte, pred)

    # Compare with the grouped (non-temporal) split for the same test size.
    g_train, g_test = ec.grouped_split(df, test_size=len(test_repos) / df["repo"].nunique())
    gyte, gpred, _ = _train_eval(g_train, g_test, feat)
    gacc = ec.accuracy(gyte, gpred)

    out = pd.DataFrame(
        [
            {"split": "temporal", "train_repos": len(train_repos),
             "test_repos": len(test_repos), "accuracy": round(acc, 4),
             "ci_low": round(lo, 4), "ci_high": round(hi, 4),
             "cutoff_date": str(cutoff.date())},
            {"split": "grouped_random", "train_repos": g_train["repo"].nunique(),
             "test_repos": g_test["repo"].nunique(), "accuracy": round(gacc, 4),
             "ci_low": "", "ci_high": "", "cutoff_date": ""},
        ]
    )
    _ensure_results()
    path = os.path.join(RESULTS, "ext_temporal.csv")
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"\nWrote {path}")


# --------------------------------------------------------------------------
# Option 3: disagreement and error analysis
# --------------------------------------------------------------------------
def step_disagreement(args):
    df = ec.load_dataset(DATA)
    feat = ec.feature_columns(df)
    train_df, test_df = _fixed_split(df)

    yte, pred, _ = _train_eval(train_df, test_df, feat)
    test_df = test_df.copy()
    test_df["checkov"] = yte
    test_df["model"] = pred
    dis = test_df[test_df["checkov"] != test_df["model"]].copy()

    summary = {
        "test_rows": len(test_df),
        "disagreements": len(dis),
        "disagree_rate": round(len(dis) / len(test_df), 4),
        "model_fail_checkov_pass": int(((dis["model"] == 1) & (dis["checkov"] == 0)).sum()),
        "model_pass_checkov_fail": int(((dis["model"] == 0) & (dis["checkov"] == 1)).sum()),
    }

    # If a second scanner is available, adjudicate the disagreements:
    # when the second scanner sides with the model, the Checkov label is a
    # likely false negative/positive; when it sides with Checkov, likely a model error.
    tfsec_path = "../data/tfsec_labels.csv"
    if os.path.exists(tfsec_path):
        tf = pd.read_csv(tfsec_path)  # repo,file_path,resource,tfsec_label (FAILED/PASSED)
        tf["tfsec"] = (tf["tfsec_label"].astype(str).str.upper() == "FAILED").astype(int)
        dis = dis.merge(tf[["repo", "file_path", "resource", "tfsec"]],
                        on=["repo", "file_path", "resource"], how="left")
        adj = dis.dropna(subset=["tfsec"])
        summary["second_scanner_sides_with_model"] = int((adj["tfsec"] == adj["model"]).sum())
        summary["second_scanner_sides_with_checkov"] = int((adj["tfsec"] == adj["checkov"]).sum())

    _ensure_results()
    pd.DataFrame([summary]).to_csv(os.path.join(RESULTS, "ext_disagreement_summary.csv"), index=False)

    # Save example disagreements for qualitative inspection.
    cols = [c for c in ["repo", "file_path", "resource", "resource_type", "provider",
                        "failed_check_ids", "checkov", "model"] if c in dis.columns]
    dis[cols].head(50).to_csv(os.path.join(RESULTS, "ext_disagreement_examples.csv"), index=False)

    for k, v in summary.items():
        print(f"{k}: {v}")
    print("\nWrote results/ext_disagreement_summary.csv and ext_disagreement_examples.csv")


# --------------------------------------------------------------------------
# Option 1: second-scanner replication
# --------------------------------------------------------------------------
def _family_ablation(train_df, test_df, feat, label_col):
    """Accuracy with all features, without resource_type, without structural."""
    structural = [c for c in ["block_chars", "num_lines", "num_attributes",
                              "num_nested_blocks", "max_brace_depth", "num_tag_pairs"]
                  if c in feat]
    variants = {
        "full": feat,
        "no_resource_type": [c for c in feat if c != "resource_type"],
        "no_structural": [c for c in feat if c not in structural],
    }
    out = {}
    for name, cols in variants.items():
        yte, pred, _ = _train_eval(train_df, test_df, cols, label_col)
        out[name] = round(ec.accuracy(yte, pred), 4)
    return out


def step_second_scanner(args):
    df = ec.load_dataset(DATA)
    tfsec_path = "../data/tfsec_labels.csv"
    if not os.path.exists(tfsec_path):
        raise SystemExit(f"Missing {tfsec_path}. Run build_tfsec_labels.py first.")
    tf = pd.read_csv(tfsec_path)
    df = df.merge(tf[["repo", "file_path", "resource", "tfsec_label"]],
                  on=["repo", "file_path", "resource"], how="inner")

    feat = ec.feature_columns(df, extra_exclude=["tfsec_label"])

    # Agreement between the two scanners (Cohen's kappa).
    c = (df["label"].astype(str).str.upper() == "FAILED").astype(int)
    t = (df["tfsec_label"].astype(str).str.upper() == "FAILED").astype(int)
    po = float(np.mean(c == t))
    pe = float(c.mean() * t.mean() + (1 - c.mean()) * (1 - t.mean()))
    kappa = (po - pe) / (1 - pe) if pe != 1 else float("nan")

    train_df, test_df = _fixed_split(df)

    rows = []
    for label_col in ["label", "tfsec_label"]:
        name = "checkov" if label_col == "label" else "tfsec"
        # headline model vs resource-type baseline
        yte, pred, _ = _train_eval(train_df, test_df, feat, label_col)
        acc = ec.accuracy(yte, pred)
        base = ec.resource_type_baseline_pred(train_df, test_df, label_col)
        bacc = ec.accuracy(yte, base)
        # leakage sanity: shuffled labels should fall to chance
        rng = np.random.default_rng(0)
        sh_train = train_df.copy()
        sh_train[label_col] = rng.permutation(sh_train[label_col].values)
        syte, spred, _ = _train_eval(sh_train, test_df, feat, label_col)
        shuffle_acc = ec.accuracy(syte, spred)
        abl = _family_ablation(train_df, test_df, feat, label_col)
        rows.append({
            "labels": name, "model_acc": round(acc, 4),
            "resource_type_acc": round(bacc, 4),
            "shuffle_acc": round(shuffle_acc, 4),
            "abl_full": abl["full"], "abl_no_resource_type": abl["no_resource_type"],
            "abl_no_structural": abl["no_structural"],
        })

    out = pd.DataFrame(rows)
    _ensure_results()
    out.to_csv(os.path.join(RESULTS, "ext_second_scanner.csv"), index=False)
    print(f"Checkov vs tfsec label agreement: Cohen's kappa = {kappa:.3f}, "
          f"raw agreement = {po:.3f}\n")
    print(out.to_string(index=False))
    print("\nWrote results/ext_second_scanner.csv")


# --------------------------------------------------------------------------
# Option 4: LLM baseline
# --------------------------------------------------------------------------
def step_llm(args):
    df = ec.load_dataset(DATA)
    pred_path = "../data/llm_predictions.csv"
    if not os.path.exists(pred_path):
        raise SystemExit(f"Missing {pred_path}. Run llm_predict.py first.")
    llm = pd.read_csv(pred_path)  # repo,file_path,resource,llm_pred (0/1)

    feat = ec.feature_columns(df)
    # The LLM judged a set of test resources; evaluate on exactly those, and train
    # the Random Forest on repositories that are not in that test set (grouped).
    test_df = df.merge(llm[["repo", "file_path", "resource", "llm_pred"]],
                       on=["repo", "file_path", "resource"], how="inner")
    if test_df.empty:
        raise SystemExit("No overlap between the dataset and llm_predictions.csv keys.")
    train_df = df[~df["repo"].isin(test_df["repo"].unique())].copy()
    yte = (test_df["label"].astype(str).str.upper() == "FAILED").astype(int).values

    # Random Forest on the same rows, for a fair comparison.
    Xtr, ytr = ec.make_xy(train_df, feat)
    model = ec.build_model(feat, seed=0)
    model.fit(Xtr, ytr)
    rf_pred = model.predict(test_df[feat])

    rows = [
        {"model": "random_forest", "n": len(test_df),
         "accuracy": round(ec.accuracy(yte, rf_pred), 4)},
        {"model": "llm", "n": len(test_df),
         "accuracy": round(ec.accuracy(yte, test_df["llm_pred"].values), 4)},
        {"model": "resource_type_baseline", "n": len(test_df),
         "accuracy": round(ec.accuracy(
             yte, ec.resource_type_baseline_pred(train_df, test_df)), 4)},
    ]
    out = pd.DataFrame(rows)
    _ensure_results()
    out.to_csv(os.path.join(RESULTS, "ext_llm.csv"), index=False)
    print(out.to_string(index=False))
    print("\nWrote results/ext_llm.csv")


STEPS = {
    "temporal": step_temporal,
    "disagreement": step_disagreement,
    "second_scanner": step_second_scanner,
    "llm": step_llm,
}


def main():
    ap = argparse.ArgumentParser(description="Paper extensions, options 1 to 4.")
    ap.add_argument("--step", required=True, choices=list(STEPS))
    ap.add_argument("--date-col", default="repo_pushed_at",
                    help="column holding a per-repository date (option 2)")
    ap.add_argument("--cutoff", type=float, default=0.8,
                    help="quantile of repo dates used as the temporal cut-off")
    args = ap.parse_args()
    STEPS[args.step](args)


if __name__ == "__main__":
    main()
