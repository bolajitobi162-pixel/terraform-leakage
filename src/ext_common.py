"""
ext_common.py
Shared helpers for the paper's extension experiments (options 1 to 4).

These reuse the same leakage discipline as experiments.py: features come only
from configuration columns, every label-derived column is excluded, and training
aborts if a label-like feature name slips through.

Tested with Python 3.13, scikit-learn 1.9, pandas 2.2+.
"""

import re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit

# Columns that are derived from the scanner's answer: never features.
LABEL_COLS = [
    "label", "num_failed", "num_passed", "fail_ratio",
    "failed_check_ids", "max_cvss_score", "max_cvss_severity",
]
# Identifier columns: never features.
ID_COLS = ["repo", "file_path", "resource"]
# A guard: any feature whose name contains one of these is treated as a leak.
LEAK_TERMS = ("check", "fail", "cvss", "severity", "passed", "verdict")

CAT_COLS = ("resource_type", "provider")


def load_dataset(path):
    """Load the resource-level dataset."""
    return pd.read_csv(path)


def feature_columns(df, extra_exclude=()):
    """Return the configuration feature columns, with the leakage guard applied."""
    exclude = set(LABEL_COLS) | set(ID_COLS) | set(extra_exclude)
    cols = [c for c in df.columns if c not in exclude]
    for c in cols:
        if any(t in c.lower() for t in LEAK_TERMS):
            raise SystemExit(
                f"LEAKAGE GUARD: feature '{c}' looks label-derived. "
                f"Add it to the exclude list or rename it."
            )
    if not cols:
        raise SystemExit("No feature columns left after exclusion.")
    return cols


def make_xy(df, feat_cols, label_col="label", positive="FAILED"):
    """Build X and a binary y (1 = failed) from a chosen label column."""
    X = df[feat_cols].copy()
    y = (df[label_col].astype(str).str.upper() == positive).astype(int)
    return X, y


def build_model(feat_cols, seed=0):
    """Random Forest pipeline: one-hot the categoricals, pass the numerics through."""
    cat = [c for c in CAT_COLS if c in feat_cols]
    num = [c for c in feat_cols if c not in cat]
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat),
            ("num", "passthrough", num),
        ]
    )
    rf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced",
        random_state=seed, n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("rf", rf)])


def grouped_split(df, group_col="repo", test_size=0.2, seed=0):
    """Split so that whole repositories go to train or test, never both."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, groups=df[group_col]))
    return df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def bootstrap_ci(test_df, y_true, y_pred, group_col="repo", n_boot=1000, seed=0):
    """
    95% CI for accuracy by resampling repositories (not rows), because rows from
    the same repository are not independent.
    """
    rng = np.random.default_rng(seed)
    work = test_df.copy()
    work["_t"] = np.asarray(y_true)
    work["_p"] = np.asarray(y_pred)
    groups = work[group_col].unique()
    accs = []
    for _ in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        rows = pd.concat([work[work[group_col] == g] for g in pick])
        accs.append(np.mean(rows["_t"].values == rows["_p"].values))
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(lo), float(hi)


def resource_type_baseline_pred(train_df, test_df, label_col="label", positive="FAILED"):
    """Majority verdict per resource_type learned on train, applied to test."""
    y_tr = (train_df[label_col].astype(str).str.upper() == positive).astype(int)
    rate = y_tr.groupby(train_df["resource_type"]).mean()
    overall = int(round(y_tr.mean()))
    return test_df["resource_type"].map(lambda t: int(rate.get(t, overall) >= 0.5)).values
