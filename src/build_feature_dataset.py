#!/usr/bin/env python3
"""
build_feature_dataset.py

Builds the SECOND-GENERATION dataset: one row per RESOURCE, where the features
describe the actual Terraform configuration and the label comes from Checkov's
verdict on that resource.

CONTRAST WITH THE FIRST DATASET
  v1:  one row per (resource, check).  Features = check_id / check_name.
       -> the feature determined the label (leakage), or the model merely
          learned per-rule base rates.
  v2:  one row per resource.           Features = ~60 configuration properties
       parsed from the .tf source (open CIDRs, wildcard policy actions,
       encryption flags, port ranges, ACLs, ...).
       -> the model must infer misconfiguration FROM the configuration.

WHAT IT DOES PER REPOSITORY
  1. Clone (shallow) — or reuse an existing clone with --clones-dir.
  2. Run Checkov, capture JSON (passed + failed checks).
  3. Parse every .tf file with tf_feature_extractor to get per-resource features.
  4. Join on (normalised file_path, normalised resource address).
  5. Aggregate the checks for each resource into labels:
        label            FAILED if >=1 check failed, else PASSED
        num_failed       count of failed checks
        num_passed       count of passed checks
        fail_ratio       num_failed / (num_failed + num_passed)
        failed_check_ids ';'-joined ids   (multi-label target)
        max_cvss_score   worst CVSS among failed checks (severity target)
        max_cvss_severity band of that score
  6. Append to dataset_features.csv, resumable via manifest.

USAGE
  # from scratch (clones repos itself)
  python3 build_feature_dataset.py --max-repos 50 --out-dir ./feature_dataset

  # or reuse clones you already have on disk
  python3 build_feature_dataset.py --clones-dir ./tf_dataset_v2/_clones \
                                   --out-dir ./feature_dataset

REQUIREMENTS
  checkov and git on PATH; GITHUB_TOKEN set if cloning from the search API.
  cvss.py and check_severity_map.py must sit alongside this file (used to
  score severity). tf_feature_extractor.py likewise.
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    requests = None

from tf_feature_extractor import extract_from_repo

try:
    from cvss import base_score, severity_band
    from check_severity_map import lookup_vector
    HAVE_CVSS = True
except ImportError:
    HAVE_CVSS = False

GITHUB_API = "https://api.github.com"


# ---------------------------------------------------------------------------
# Address normalisation — makes Checkov's addresses match the parser's
# ---------------------------------------------------------------------------

_INDEX_SUFFIX = re.compile(r'\[[^\]]*\]')
_MODULE_PREFIX = re.compile(r'^(?:module\.[^.]+\.)+')


def norm_resource(addr):
    """
    'module.vpc.aws_instance.node["one"]'  ->  'aws_instance.node'
    'aws_s3_bucket.data'                   ->  'aws_s3_bucket.data'
    """
    if not addr:
        return ""
    a = _INDEX_SUFFIX.sub("", str(addr))
    a = _MODULE_PREFIX.sub("", a)
    return a.strip()


def norm_path(p):
    """Normalise to a leading-slash, forward-slash relative path."""
    if not p:
        return ""
    p = str(p).replace("\\", "/")
    if not p.startswith("/"):
        p = "/" + p
    return p


# ---------------------------------------------------------------------------
# GitHub search + clone (same approach as collect_tf_dataset.py)
# ---------------------------------------------------------------------------

def gh_headers():
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        print("[warn] No GITHUB_TOKEN set — search will be rate limited.",
              file=sys.stderr)
    return headers


def search_terraform_repos(max_repos, min_stars=5):
    if requests is None:
        print("[error] the 'requests' package is required to search GitHub. "
              "Install it, or use --clones-dir with repos you already have.",
              file=sys.stderr)
        sys.exit(1)
    repos, page = [], 1
    while len(repos) < max_repos:
        params = {"q": f"language:HCL stars:>={min_stars}", "sort": "stars",
                  "order": "desc", "per_page": 30, "page": page}
        r = requests.get(f"{GITHUB_API}/search/repositories",
                         headers=gh_headers(), params=params)
        if r.status_code == 403:
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(reset - time.time(), 5)
            print(f"[rate-limit] sleeping {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
            continue
        r.raise_for_status()
        items = r.json().get("items", [])
        if not items:
            break
        for it in items:
            repos.append({"full_name": it["full_name"], "clone_url": it["clone_url"]})
            if len(repos) >= max_repos:
                break
        page += 1
        time.sleep(1)
    return repos[:max_repos]


def clone_repo(repo, scratch_dir):
    dest = scratch_dir / repo["full_name"].replace("/", "__")
    if dest.exists():
        shutil.rmtree(dest)
    try:
        subprocess.run(["git", "clone", "--depth", "1", "--quiet",
                        repo["clone_url"], str(dest)],
                       check=True, timeout=180,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return dest
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        print(f"[skip] clone failed: {repo['full_name']}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Checkov
# ---------------------------------------------------------------------------

def run_checkov(repo_dir, timeout):
    try:
        res = subprocess.run(
            ["checkov", "-d", str(repo_dir), "--framework", "terraform",
             "--output", "json"],
            check=False, timeout=timeout, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        print(f"[skip] checkov timed out on {repo_dir.name}", file=sys.stderr)
        return None
    out = res.stdout.strip()
    if not out:
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        try:
            return json.loads(out[out.index("["):])
        except (ValueError, json.JSONDecodeError):
            return None


def collect_checks(checkov_json):
    """
    Return {(norm_path, norm_resource): {'failed': [...], 'passed': [...]}}
    where each list holds (check_id, check_name).
    """
    index = {}
    reports = checkov_json if isinstance(checkov_json, list) else [checkov_json]
    for report in reports:
        results = report.get("results", {}) or {}
        for key, bucket in (("failed_checks", "failed"), ("passed_checks", "passed")):
            for chk in results.get(key, []) or []:
                k = (norm_path(chk.get("file_path", "")),
                     norm_resource(chk.get("resource", "")))
                entry = index.setdefault(k, {"failed": [], "passed": []})
                entry[bucket].append((chk.get("check_id", ""),
                                      chk.get("check_name", "")))
    return index


# ---------------------------------------------------------------------------
# Join + label
# ---------------------------------------------------------------------------

def score_worst(failed_checks):
    """Return (max_score, band) across failed checks, or (0.0, 'NONE')."""
    if not failed_checks or not HAVE_CVSS:
        return 0.0, "NONE"
    best = 0.0
    for cid, cname in failed_checks:
        vector, _src = lookup_vector(cid, cname)
        best = max(best, base_score(vector))
    return best, severity_band(best)


def build_rows(repo_name, repo_dir, check_index):
    rows = []
    for feats in extract_from_repo(repo_dir):
        key = (norm_path(feats["file_path"]), norm_resource(feats["resource"]))
        checks = check_index.get(key)
        if checks is None:
            continue                      # resource Checkov didn't evaluate
        failed, passed = checks["failed"], checks["passed"]
        if not failed and not passed:
            continue
        worst_score, worst_band = score_worst(failed)
        row = dict(feats)
        row["repo"] = repo_name
        row["label"] = "FAILED" if failed else "PASSED"
        row["num_failed"] = len(failed)
        row["num_passed"] = len(passed)
        row["fail_ratio"] = round(len(failed) / (len(failed) + len(passed)), 4)
        row["failed_check_ids"] = ";".join(sorted({c for c, _ in failed}))
        row["max_cvss_score"] = worst_score
        row["max_cvss_severity"] = worst_band
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def append_rows(rows, csv_path, seen):
    new = []
    for r in rows:
        k = (r["repo"], r["file_path"], r["resource"])
        if k in seen:
            continue
        seen.add(k)
        new.append(r)
    if not new:
        return 0
    header_needed = not csv_path.exists()
    fieldnames = sorted(new[0].keys())
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if header_needed:
            w.writeheader()
        w.writerows(new)
    return len(new)


def load_seen(csv_path):
    seen = set()
    if csv_path.exists():
        with open(csv_path, newline="") as fh:
            for r in csv.DictReader(fh):
                seen.add((r["repo"], r["file_path"], r["resource"]))
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="./feature_dataset")
    ap.add_argument("--clones-dir", default=None,
                    help="Directory of already-cloned repos (skips GitHub search)")
    ap.add_argument("--max-repos", type=int, default=30)
    ap.add_argument("--min-stars", type=int, default=5)
    ap.add_argument("--checkov-timeout", type=int, default=600)
    ap.add_argument("--keep-clones", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "dataset_features.csv"
    manifest_path = out_dir / "manifest.json"

    done = set(json.loads(manifest_path.read_text())) if manifest_path.exists() else set()
    seen = load_seen(csv_path)

    if not HAVE_CVSS:
        print("[warn] cvss.py / check_severity_map.py not found — severity "
              "columns will be blank. Put them alongside this script.",
              file=sys.stderr)

    # --- decide the work list -------------------------------------------
    if args.clones_dir:
        clones_root = Path(args.clones_dir)
        if not clones_root.is_dir():
            print(f"[error] not a directory: {clones_root}", file=sys.stderr)
            sys.exit(1)
        targets = [(d.name.replace("__", "/"), d)
                   for d in sorted(clones_root.iterdir()) if d.is_dir()]
        targets = [t for t in targets if t[0] not in done]
        scratch = None
        print(f"[info] using {len(targets)} existing clones from {clones_root}")
    else:
        scratch = out_dir / "_clones"
        scratch.mkdir(exist_ok=True)
        repos = search_terraform_repos(args.max_repos * 2, args.min_stars)
        repos = [r for r in repos if r["full_name"] not in done][: args.max_repos]
        targets = [(r["full_name"], r) for r in repos]
        print(f"[info] {len(targets)} repos to process")

    total = 0
    for i, (name, target) in enumerate(targets, 1):
        print(f"[{i}/{len(targets)}] {name}")

        if args.clones_dir:
            repo_dir = target
        else:
            repo_dir = clone_repo(target, scratch)
            if repo_dir is None:
                continue

        cj = run_checkov(repo_dir, args.checkov_timeout)
        if cj is None:
            print("  [skip] no checkov output")
        else:
            index = collect_checks(cj)
            rows = build_rows(name, repo_dir, index)
            added = append_rows(rows, csv_path, seen)
            total += added
            matched = len(rows)
            print(f"  [ok] {matched} resources matched, {added} new rows")

        done.add(name)
        manifest_path.write_text(json.dumps(sorted(done)))

        if scratch is not None and not args.keep_clones and repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)

    print(f"\n[done] {total} new resource rows -> {csv_path}")


if __name__ == "__main__":
    main()
