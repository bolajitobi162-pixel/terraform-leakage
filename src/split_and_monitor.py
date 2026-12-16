#!/usr/bin/env python3
"""
split_and_monitor.py

Two jobs, both about doing the train/test evaluation HONESTLY and being able to
SEE the model learn.

  MODE 1 — split      Divide the dataset into train / test sets, either by
                      repository group (recommended) or by plain random rows.

  MODE 2 — monitor    Produce a LEARNING CURVE for ONE feature-set variant:
                      retrain on growing slices of the training data and record
                      train vs test score at each size. This shows whether the
                      model is still improving with more data (curve rising) or
                      has plateaued (curve flat = "finished learning"), and
                      whether it is over- or under-fitting (gap between lines).

  MODE 3 — compare    Produce learning curves for ALL THREE ablation variants
                      (full / no-resource-type / no-structural) and overlay
                      them on a single figure. This is the convergence plot for
                      the ablation study.

WHY GROUPED SPLIT
  Rows from the same repository resemble each other. If some rows of a repo
  train the model and others test it, the test score is optimistic — the model
  half-recognises the repo. Splitting by repo (GroupShuffleSplit) forces the
  test set to be ENTIRELY unseen organisations, which is the real question:
  does this generalise beyond the repos it learned from?

USAGE
  # 1. make an honest train/test split, grouped by repo
  python3 split_and_monitor.py split \\
      --data feature_dataset/dataset_features.csv \\
      --out-dir feature_dataset --group-by repo --test-size 0.2

  # -> writes train.csv and test.csv

  # 2. train on train.csv, evaluate on the untouched test.csv
  python3 train_models_v2.py --data feature_dataset/train.csv --out-dir models_v2
  python3 predict.py --models models_v2 --evaluate feature_dataset/test.csv

  # 3. learning curve for one variant
  python3 split_and_monitor.py monitor \\
      --data feature_dataset/train.csv --out-dir models_v2 --group-by repo

  # 3b. a single variant with an ablation applied
  python3 split_and_monitor.py monitor \\
      --data feature_dataset/train.csv --out-dir models_v2 \\
      --drop-structural --label "no-structural"

  # 4. ALL THREE variants overlaid on one figure (the ablation convergence plot)
  python3 split_and_monitor.py compare \\
      --data feature_dataset/train.csv --out-dir models_v2 --group-by repo
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


LABEL_DERIVED = {"label", "num_failed", "num_passed", "fail_ratio",
                 "failed_check_ids", "max_cvss_score", "max_cvss_severity"}
IDENTIFIER = {"repo", "file_path", "resource"}
CATEGORICAL = ["resource_type", "provider"]

# Must match train_models_v2.STRUCTURAL so the curves describe the same
# variants as the ablation table.
STRUCTURAL = ["block_chars", "num_lines", "num_attributes",
              "num_nested_blocks", "max_brace_depth", "num_tag_pairs"]

# The three variants reported in the ablation study.
VARIANTS = [
    ("full",         dict(drop_resource_type=False, drop_structural=False)),
    ("no-resource-type", dict(drop_resource_type=True,  drop_structural=False)),
    ("no-structural",    dict(drop_resource_type=False, drop_structural=True)),
]

VARIANT_COLOURS = {"full": "#2563eb",
                   "no-resource-type": "#dc2626",
                   "no-structural": "#059669"}


def feature_frame(df, drop_resource_type=False, drop_structural=False):
    excluded = LABEL_DERIVED | IDENTIFIER
    if drop_structural:
        excluded = excluded | set(STRUCTURAL)

    cats = [c for c in CATEGORICAL if c in df.columns and c not in excluded]
    if drop_resource_type and "resource_type" in cats:
        cats.remove("resource_type")

    nums = [c for c in df.columns
            if c not in excluded and c not in CATEGORICAL
            and pd.api.types.is_numeric_dtype(df[c])]

    leaked = (set(cats) | set(nums)) & (LABEL_DERIVED | IDENTIFIER)
    assert not leaked, f"LEAKAGE: label-derived columns in features: {leaked}"
    return cats, nums


def build_pipeline(cats, nums, seed):
    """The same estimator configuration used in train_models_v2.py."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    return Pipeline([
        ("pre", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cats),
            ("num", "passthrough", nums)])),
        ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                       n_jobs=-1, random_state=seed,
                                       class_weight="balanced")),
    ])


def compute_curve(df, cats, nums, groups, points, folds, seed):
    """Return (train_sizes, train_mean, train_std, test_mean, test_std)."""
    from sklearn.model_selection import learning_curve, GroupShuffleSplit
    from sklearn.metrics import make_scorer, f1_score

    X = df[cats + nums]
    y = (df["label"] == "FAILED").astype(int)
    cv = (GroupShuffleSplit(n_splits=folds, test_size=0.2, random_state=seed)
          if groups is not None else folds)

    sizes, train_scores, test_scores = learning_curve(
        build_pipeline(cats, nums, seed), X, y, groups=groups, cv=cv,
        train_sizes=np.linspace(0.1, 1.0, points),
        scoring=make_scorer(f1_score, pos_label=1),
        n_jobs=-1, shuffle=True, random_state=seed)

    return (sizes, train_scores.mean(1), train_scores.std(1),
            test_scores.mean(1), test_scores.std(1))


def describe_curve(test_mean, train_mean):
    gap = train_mean[-1] - test_mean[-1]
    gain = test_mean[-1] - test_mean[-2] if len(test_mean) > 1 else 0.0
    return {
        "final": test_mean[-1],
        "gap": gap,
        "gain": gain,
        "fit": "overfitting" if gap > 0.10 else "healthy",
        "converged": "plateaued" if abs(gain) < 0.01 else "still improving",
    }


# ---------------------------------------------------------------------------
# MODE 1: split
# ---------------------------------------------------------------------------

def do_split(args):
    df = pd.read_csv(args.data)
    print(f"[info] loaded {len(df)} rows")

    if args.group_by and args.group_by in df.columns:
        from sklearn.model_selection import GroupShuffleSplit
        groups = df[args.group_by]
        gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size,
                                random_state=args.seed)
        train_idx, test_idx = next(gss.split(df, groups=groups))
        method = f"grouped by '{args.group_by}'"
    else:
        from sklearn.model_selection import train_test_split
        strat = df["label"] if "label" in df.columns else None
        train_idx, test_idx = train_test_split(
            np.arange(len(df)), test_size=args.test_size,
            random_state=args.seed, stratify=strat)
        method = "random rows (stratified by label)"

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    print(f"\n=== Split ({method}) ===")
    print(f"  train: {len(train_df):>6} rows")
    print(f"  test:  {len(test_df):>6} rows")

    if args.group_by and args.group_by in df.columns:
        tr_g = set(train_df[args.group_by])
        te_g = set(test_df[args.group_by])
        overlap = tr_g & te_g
        print(f"  train {args.group_by}s: {len(tr_g)}   test {args.group_by}s: {len(te_g)}")
        print(f"  overlap: {len(overlap)}  "
              f"({'LEAK!' if overlap else 'clean — no group in both sets'})")

    if "label" in df.columns:
        print("\n  label balance:")
        for name, d in (("train", train_df), ("test", test_df)):
            vc = d["label"].value_counts()
            frac = 100 * vc.get("FAILED", 0) / len(d)
            print(f"    {name}: {dict(vc)}  ({frac:.1f}% FAILED)")

    print(f"\n[saved] {out_dir/'train.csv'} and {out_dir/'test.csv'}")


# ---------------------------------------------------------------------------
# MODE 2: monitor (learning curve)
# ---------------------------------------------------------------------------

def do_monitor(args):
    df = pd.read_csv(args.data)
    df = df[df["label"].isin(["FAILED", "PASSED"])].copy()
    cats, nums = feature_frame(df, args.drop_resource_type, args.drop_structural)
    groups = df[args.group_by] if (args.group_by and args.group_by in df.columns) else None

    label = args.label or ("no-resource-type" if args.drop_resource_type
                           else "no-structural" if args.drop_structural else "full")

    print(f"[info] variant '{label}': {len(cats)} categorical + {len(nums)} numeric features")
    print(f"[info] computing learning curve over {args.points} sizes, "
          f"{args.folds} folds ({'grouped' if groups is not None else 'plain'} CV)...")

    sizes, tr_mean, tr_std, te_mean, te_std = compute_curve(
        df, cats, nums, groups, args.points, args.folds, args.seed)

    print("\n=== Learning curve (F1 on the 'misconfigured' class) ===")
    print(f"  {'train_size':>10}  {'train_F1':>9}  {'test_F1':>9}  {'gap':>6}")
    for n, a, b in zip(sizes, tr_mean, te_mean):
        print(f"  {int(n):>10}  {a:>9.3f}  {b:>9.3f}  {a-b:>6.3f}")

    d = describe_curve(te_mean, tr_mean)
    print("\n  interpretation:")
    print(f"    final validation F1:  {d['final']:.3f}")
    print(f"    train-test gap:       {d['gap']:.3f}  ({d['fit']})")
    print(f"    gain from last +data: {d['gain']:+.3f}  ({d['converged']})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = label.replace(" ", "_")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(sizes, tr_mean, "o-", label="Training F1", color="#2563eb")
        plt.fill_between(sizes, tr_mean-tr_std, tr_mean+tr_std, alpha=0.15, color="#2563eb")
        plt.plot(sizes, te_mean, "o-", label="Validation F1 (unseen repos)", color="#dc2626")
        plt.fill_between(sizes, te_mean-te_std, te_mean+te_std, alpha=0.15, color="#dc2626")
        plt.xlabel("Training examples")
        plt.ylabel("F1 (misconfigured class)")
        plt.title(f"Learning curve — {label}")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        dest = out_dir / f"learning_curve_{slug}.png"
        plt.savefig(dest, dpi=130, bbox_inches="tight")
        print(f"\n[saved] {dest}")
    except ImportError:
        print("\n[note] matplotlib not installed — text table only. "
              "pip install matplotlib --break-system-packages for the plot.")

    pd.DataFrame({"train_size": sizes.astype(int), "train_f1": tr_mean,
                  "test_f1": te_mean}).to_csv(
        out_dir / f"learning_curve_{slug}.csv", index=False)
    print(f"[saved] {out_dir/('learning_curve_'+slug+'.csv')}")


# ---------------------------------------------------------------------------
# MODE 3: compare — all three ablation variants on one figure
# ---------------------------------------------------------------------------

def do_compare(args):
    df = pd.read_csv(args.data)
    df = df[df["label"].isin(["FAILED", "PASSED"])].copy()
    groups = df[args.group_by] if (args.group_by and args.group_by in df.columns) else None

    print(f"[info] {len(df)} rows, "
          f"{'grouped' if groups is not None else 'plain'} CV, "
          f"{args.points} sizes x {args.folds} folds x {len(VARIANTS)} variants")
    print("[info] this trains many models — expect several minutes.\n")

    results = {}
    for name, opts in VARIANTS:
        cats, nums = feature_frame(df, **opts)
        print(f"  [{name}] {len(cats)} categorical + {len(nums)} numeric features ...",
              flush=True)
        sizes, tr_m, tr_s, te_m, te_s = compute_curve(
            df, cats, nums, groups, args.points, args.folds, args.seed)
        results[name] = dict(sizes=sizes, train=tr_m, train_std=tr_s,
                             test=te_m, test_std=te_s,
                             n_features=len(cats) + len(nums))
        d = describe_curve(te_m, tr_m)
        print(f"      final validation F1 {d['final']:.3f}  "
              f"gap {d['gap']:.3f} ({d['fit']})  {d['converged']}")

    # ---- comparison table ----
    print("\n=== Convergence comparison (validation F1, misconfigured class) ===")
    header = f"  {'train_size':>10}" + "".join(f"  {n:>18}" for n, _ in VARIANTS)
    print(header)
    ref = results[VARIANTS[0][0]]["sizes"]
    for i, n in enumerate(ref):
        row = f"  {int(n):>10}"
        for name, _ in VARIANTS:
            row += f"  {results[name]['test'][i]:>18.3f}"
        print(row)

    print("\n  final:")
    base = results["full"]["test"][-1]
    for name, _ in VARIANTS:
        r = results[name]
        d = describe_curve(r["test"], r["train"])
        delta = r["test"][-1] - base
        print(f"    {name:<18} F1 {d['final']:.3f}  "
              f"({delta:+.3f} vs full)  gap {d['gap']:.3f}  {d['converged']}")

    # ---- combined plot ----
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

        # left: validation curves overlaid (the key figure)
        ax = axes[0]
        for name, _ in VARIANTS:
            r = results[name]
            c = VARIANT_COLOURS[name]
            ax.plot(r["sizes"], r["test"], "o-", color=c,
                    label=f"{name} ({r['n_features']} feats)")
            ax.fill_between(r["sizes"], r["test"]-r["test_std"],
                            r["test"]+r["test_std"], alpha=0.12, color=c)
        ax.set_xlabel("Training examples")
        ax.set_ylabel("F1 (misconfigured class)")
        ax.set_title("Validation performance on unseen repositories")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

        # right: train vs validation per variant, to show the fit gap
        ax = axes[1]
        for name, _ in VARIANTS:
            r = results[name]
            c = VARIANT_COLOURS[name]
            ax.plot(r["sizes"], r["train"], "--", color=c, alpha=0.55)
            ax.plot(r["sizes"], r["test"], "o-", color=c, label=name)
        ax.set_xlabel("Training examples")
        ax.set_title("Training (dashed) vs validation (solid)")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

        fig.suptitle("Learning curves by feature-set variant", y=1.00)
        dest = out_dir / "learning_curve_comparison.png"
        plt.savefig(dest, dpi=130, bbox_inches="tight")
        print(f"\n[saved] {dest}")
    except ImportError:
        print("\n[note] matplotlib not installed — tables only. "
              "pip install matplotlib --break-system-packages for the figure.")

    # ---- tidy CSV ----
    rows = []
    for name, _ in VARIANTS:
        r = results[name]
        for i, n in enumerate(r["sizes"]):
            rows.append({"variant": name, "n_features": r["n_features"],
                         "train_size": int(n),
                         "train_f1": r["train"][i], "test_f1": r["test"][i],
                         "test_std": r["test_std"][i]})
    pd.DataFrame(rows).to_csv(out_dir / "learning_curve_comparison.csv", index=False)
    print(f"[saved] {out_dir/'learning_curve_comparison.csv'}")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    sp = sub.add_parser("split", help="Make an honest train/test split")
    sp.add_argument("--data", required=True)
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--group-by", default="repo",
                    help="Column to group by so no group spans both sets "
                         "(default: repo; pass '' for a plain random split)")
    sp.add_argument("--test-size", type=float, default=0.2)
    sp.add_argument("--seed", type=int, default=42)

    mp = sub.add_parser("monitor", help="Learning curve for one variant")
    mp.add_argument("--data", required=True)
    mp.add_argument("--out-dir", required=True)
    mp.add_argument("--group-by", default="repo")
    mp.add_argument("--points", type=int, default=8, help="Points on the curve")
    mp.add_argument("--folds", type=int, default=3, help="CV folds per point")
    mp.add_argument("--seed", type=int, default=42)
    mp.add_argument("--drop-resource-type", action="store_true",
                    help="Ablation: exclude resource_type")
    mp.add_argument("--drop-structural", action="store_true",
                    help="Ablation: exclude block-size features")
    mp.add_argument("--label", default=None,
                    help="Name for this variant (used in the title and filename)")

    cp = sub.add_parser("compare",
                        help="Learning curves for all three variants, overlaid")
    cp.add_argument("--data", required=True)
    cp.add_argument("--out-dir", required=True)
    cp.add_argument("--group-by", default="repo")
    cp.add_argument("--points", type=int, default=6, help="Points per curve")
    cp.add_argument("--folds", type=int, default=3, help="CV folds per point")
    cp.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.mode == "split":
        do_split(args)
    elif args.mode == "compare":
        do_compare(args)
    else:
        do_monitor(args)


if __name__ == "__main__":
    main()
