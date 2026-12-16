#!/usr/bin/env python3
"""
predict.py

Runs the TRAINED v2 models against Terraform the models have never seen, and
produces a risk report. This is the "framework in use" step — no Checkov
required at prediction time, because the models infer misconfiguration from the
configuration itself.

TWO MODES

  1. SCAN MODE — point it at a directory of .tf files:
         python3 predict.py --models models_v2 --scan /path/to/terraform

     Parses every resource, runs the three models, and reports:
        misconfigured?   probability   predicted severity   likely check types

  2. EVALUATE MODE — point it at a labelled CSV (e.g. a held-out dataset built
     by build_feature_dataset.py from repos NOT used in training):
         python3 predict.py --models models_v2 --evaluate holdout.csv

     Same predictions, plus accuracy/precision/recall against the true labels.
     This is the honest generalisation test: performance on repositories the
     model never saw during training.

OUTPUT
  Prints a summary table and writes predictions.csv next to the models.

NOTE ON THE SEVERITY COLUMN
  The severity model predicts the CVSS band of the WORST expected finding.
  It is a prediction, not a measurement — for a definitive rating, run the
  actual scanner. The value here is triage: ranking resources before scanning.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from tf_feature_extractor import extract_from_repo, extract_from_file


def load_models(models_dir):
    models_dir = Path(models_dir)
    schema_path = models_dir / "feature_columns.json"
    if not schema_path.exists():
        print(f"[error] {schema_path} not found. Re-run train_models_v2.py "
              "(it writes the feature schema needed for inference).",
              file=sys.stderr)
        sys.exit(1)
    schema = json.loads(schema_path.read_text())

    bundle = {"schema": schema}
    for name, fname in (("binary", "binary_model.joblib"),
                        ("severity", "severity_model.joblib"),
                        ("multilabel", "multilabel_model.joblib")):
        path = models_dir / fname
        bundle[name] = joblib.load(path) if path.exists() else None
        if bundle[name] is None:
            print(f"[warn] {fname} missing — skipping that prediction.",
                  file=sys.stderr)

    classes_path = models_dir / "multilabel_classes.json"
    bundle["multilabel_classes"] = (json.loads(classes_path.read_text())
                                    if classes_path.exists() else [])
    return bundle


def align_features(df, schema):
    """Rebuild the exact training feature matrix; fill anything missing."""
    cats, nums = schema["categorical"], schema["numeric"]
    out = pd.DataFrame(index=df.index)
    for c in cats:
        out[c] = df[c] if c in df.columns else "unknown"
    for c in nums:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1) if c in df.columns else -1
    return out


def features_from_terraform(target):
    target = Path(target)
    if target.is_dir():
        rows = list(extract_from_repo(target))
    elif target.suffix == ".tf":
        rows = list(extract_from_file(target, target.parent))
    else:
        print(f"[error] not a .tf file or directory: {target}", file=sys.stderr)
        sys.exit(1)
    if not rows:
        print("[error] no Terraform resources found.", file=sys.stderr)
        sys.exit(1)
    return pd.DataFrame(rows)


def predict(df, bundle):
    X = align_features(df, bundle["schema"])
    out = pd.DataFrame({
        "resource": df.get("resource", ""),
        "file_path": df.get("file_path", ""),
        "resource_type": df.get("resource_type", ""),
    })

    if bundle["binary"] is not None:
        pred = bundle["binary"].predict(X)
        out["predicted"] = ["MISCONFIGURED" if p == 1 else "COMPLIANT" for p in pred]
        try:
            out["confidence"] = bundle["binary"].predict_proba(X)[:, 1].round(3)
        except Exception:
            out["confidence"] = float("nan")

    if bundle["severity"] is not None:
        out["predicted_severity"] = bundle["severity"].predict(X)
        # Only meaningful where the binary model says misconfigured.
        if "predicted" in out.columns:
            out.loc[out["predicted"] == "COMPLIANT", "predicted_severity"] = "-"

    if bundle["multilabel"] is not None and bundle["multilabel_classes"]:
        Y = bundle["multilabel"].predict(X)
        classes = bundle["multilabel_classes"]
        out["likely_checks"] = [
            ";".join(c for c, flag in zip(classes, row) if flag) or "-"
            for row in Y
        ]
        if "predicted" in out.columns:
            out.loc[out["predicted"] == "COMPLIANT", "likely_checks"] = "-"

    return out


def rank_key(sev):
    order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "NONE": 4, "-": 5}
    return order.get(str(sev), 5)


def print_report(out):
    total = len(out)
    if "predicted" not in out.columns:
        print(out.head(30).to_string(index=False))
        return

    flagged = (out["predicted"] == "MISCONFIGURED").sum()
    print(f"\n=== Scan report ===")
    print(f"  resources analysed: {total}")
    print(f"  flagged as misconfigured: {flagged} ({100*flagged/total:.1f}%)")

    if "predicted_severity" in out.columns:
        sev = out.loc[out["predicted"] == "MISCONFIGURED", "predicted_severity"]
        if len(sev):
            print("\n  predicted severity of flagged resources:")
            for band in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
                n = (sev == band).sum()
                if n:
                    print(f"    {band:<10} {n}")

    view = out[out["predicted"] == "MISCONFIGURED"].copy()
    if len(view):
        if "predicted_severity" in view.columns:
            view["_k"] = view["predicted_severity"].map(rank_key)
            view = view.sort_values(["_k", "confidence"], ascending=[True, False])
            view = view.drop(columns=["_k"])
        cols = [c for c in ["resource", "predicted_severity", "confidence",
                            "likely_checks", "file_path"] if c in view.columns]
        print("\n  highest-risk resources:")
        print(view[cols].head(20).to_string(index=False))


def evaluate(out, truth_df):
    from sklearn.metrics import classification_report
    if "label" not in truth_df.columns:
        print("[warn] no 'label' column — cannot evaluate.", file=sys.stderr)
        return
    y_true = (truth_df["label"] == "FAILED").astype(int)
    y_pred = (out["predicted"] == "MISCONFIGURED").astype(int)
    print("\n=== Generalisation on held-out data ===")
    print(classification_report(y_true, y_pred,
                                target_names=["compliant", "misconfigured"],
                                zero_division=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", required=True, help="Directory of trained models")
    ap.add_argument("--scan", help="Directory or .tf file to analyse")
    ap.add_argument("--evaluate", help="Labelled CSV from build_feature_dataset.py")
    ap.add_argument("--out", default=None, help="Where to write predictions.csv")
    args = ap.parse_args()

    if not args.scan and not args.evaluate:
        print("[error] give either --scan or --evaluate", file=sys.stderr)
        sys.exit(1)

    bundle = load_models(args.models)

    if args.scan:
        df = features_from_terraform(args.scan)
        print(f"[info] parsed {len(df)} resources from {args.scan}")
        out = predict(df, bundle)
        print_report(out)
    else:
        path = Path(args.evaluate)
        if not path.exists():
            print(f"[error] not found: {path}", file=sys.stderr)
            sys.exit(1)
        df = pd.read_csv(path)
        print(f"[info] loaded {len(df)} labelled rows from {path}")
        out = predict(df, bundle)
        print_report(out)
        evaluate(out, df)

    dest = Path(args.out) if args.out else Path(args.models) / "predictions.csv"
    out.to_csv(dest, index=False)
    print(f"\n[saved] {dest}")


if __name__ == "__main__":
    main()
