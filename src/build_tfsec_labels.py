"""
build_tfsec_labels.py  (option 1 data generation)

Run a second scanner (tfsec, or Trivy's config scanner) on the same repositories
you mined for Checkov, and emit a resource-level label file aligned to the dataset:

    data/tfsec_labels.csv  with columns  repo,file_path,resource,tfsec_label

A resource is FAILED if the second scanner flags it, otherwise PASSED. The join
key is (repo, file_path, resource), the same key build_feature_dataset.py used for
Checkov, so you can compare the two scanners row for row.

Prerequisites:
  * tfsec on PATH (https://github.com/aquasecurity/tfsec), or adapt run_scanner()
    for Trivy:  trivy config --format json <repo_dir>
  * the repositories cloned locally, one directory per repo

Usage:
    python build_tfsec_labels.py --repos-dir /path/to/clones \
        --dataset ../data/dataset_features.csv --out ../data/tfsec_labels.csv

Note on paths: file_path in your dataset was normalised by build_feature_dataset.py.
This script normalises each finding's path to be relative to the repo directory.
If your dataset used a different convention, adjust normalise_path() so the two match.
"""

import argparse
import json
import os
import subprocess
import sys
import pandas as pd


def repo_dir_for(repos_dir, repo):
    """Map a dataset repo name (owner/name) to its local clone directory."""
    candidates = [
        os.path.join(repos_dir, repo),                 # owner/name
        os.path.join(repos_dir, repo.replace("/", "__")),
        os.path.join(repos_dir, repo.split("/")[-1]),  # name only
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None


def normalise_path(path, repo_dir):
    """Path relative to the repo directory, forward slashes."""
    try:
        rel = os.path.relpath(path, repo_dir)
    except ValueError:
        rel = path
    return rel.replace("\\", "/").lstrip("./")


def run_scanner(repo_dir):
    """
    Run tfsec and return a set of (normalised_file_path, resource_address) that failed.
    Adapt this function for a different scanner.
    """
    failed = set()
    try:
        proc = subprocess.run(
            ["tfsec", repo_dir, "--format", "json", "--soft-fail", "--no-colour"],
            capture_output=True, text=True, timeout=1800,
        )
    except FileNotFoundError:
        sys.exit("tfsec not found on PATH. Install it or adapt run_scanner().")
    except subprocess.TimeoutExpired:
        print(f"  timeout on {repo_dir}, skipping", file=sys.stderr)
        return failed
    if not proc.stdout.strip():
        return failed
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        print(f"  could not parse tfsec output for {repo_dir}", file=sys.stderr)
        return failed
    for r in (data.get("results") or []):
        res = r.get("resource")                 # e.g. aws_s3_bucket.data
        loc = r.get("location") or {}
        fname = loc.get("filename")
        if res and fname:
            failed.add((normalise_path(fname, repo_dir), res))
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-dir", required=True)
    ap.add_argument("--dataset", default="../data/dataset_features.csv")
    ap.add_argument("--out", default="../data/tfsec_labels.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.dataset, usecols=["repo", "file_path", "resource"])
    rows = []
    for repo, sub in df.groupby("repo"):
        rd = repo_dir_for(args.repos_dir, repo)
        if rd is None:
            print(f"skip {repo}: no local clone found", file=sys.stderr)
            continue
        failed = run_scanner(rd)
        for _, r in sub.iterrows():
            key = (str(r["file_path"]).replace("\\", "/").lstrip("./"), r["resource"])
            rows.append({
                "repo": repo, "file_path": r["file_path"], "resource": r["resource"],
                "tfsec_label": "FAILED" if key in failed else "PASSED",
            })
        print(f"{repo}: {len(failed)} failed resources")

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nWrote {args.out} ({len(out)} rows, "
          f"{(out['tfsec_label'] == 'FAILED').mean():.1%} failed)")


if __name__ == "__main__":
    main()
