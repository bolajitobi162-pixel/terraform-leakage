#!/usr/bin/env python3
"""
dataset_status.py

Reports the progress of build_feature_dataset.py: which repositories have been
processed, which actually produced rows, which were processed but yielded
nothing (timeouts / no Terraform / no matches), and which are still pending.

HOW IT WORKS
  Three sources are cross-referenced:
    manifest.json          repos the builder has FINISHED with (done)
    dataset_features.csv   repos that actually CONTRIBUTED rows
    --clones-dir           repos AVAILABLE to process (optional)

  done - contributed        = processed but empty  (worth investigating)
  available - done          = still pending

USAGE
  # basic — just the out-dir
  python3 dataset_status.py --out-dir ./feature_dataset

  # also compare against the clones you intend to process
  python3 dataset_status.py --out-dir ./feature_dataset \\
                            --clones-dir ./tf_dataset_v2/_clones

  # list every repo name, not just the summary
  python3 dataset_status.py --out-dir ./feature_dataset --verbose

  # write the pending list to a file
  python3 dataset_status.py --out-dir ./feature_dataset \\
                            --clones-dir ./clones --save-pending pending.txt

  # ALSO query GitHub: how much of the available corpus have I covered?
  export GITHUB_TOKEN=ghp_...
  python3 dataset_status.py --out-dir ./feature_dataset --check-github \\
                            --min-stars 5 --fetch-limit 300

  # export the full per-repo status table
  python3 dataset_status.py --out-dir ./feature_dataset --export status.csv
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

try:
    import requests
except ImportError:
    requests = None

try:
    import pandas as pd
except ImportError:
    pd = None


def load_manifest(out_dir):
    path = out_dir / "manifest.json"
    if not path.exists():
        return set(), False
    try:
        return set(json.loads(path.read_text())), True
    except (ValueError, OSError):
        print(f"[warn] could not read {path}", file=sys.stderr)
        return set(), False


def load_dataset(out_dir):
    """Return (repo -> row count, total_rows, exists)."""
    path = out_dir / "dataset_features.csv"
    if not path.exists():
        return Counter(), 0, False

    if pd is not None:
        try:
            df = pd.read_csv(path, usecols=["repo"])
            return Counter(df["repo"].astype(str)), len(df), True
        except Exception:
            pass

    # csv fallback if pandas is unavailable or the read failed
    import csv
    counts = Counter()
    total = 0
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            counts[row.get("repo", "")] += 1
            total += 1
    return counts, total, True


def load_available(clones_dir):
    """Repo names implied by the clone folder layout (org__name -> org/name)."""
    if clones_dir is None:
        return None
    path = Path(clones_dir)
    if not path.is_dir():
        print(f"[warn] --clones-dir not a directory: {path}", file=sys.stderr)
        return None
    return {d.name.replace("__", "/") for d in path.iterdir() if d.is_dir()}


# ---------------------------------------------------------------------------
# GitHub corpus lookup — how much of the searchable universe have we covered?
# ---------------------------------------------------------------------------

GITHUB_API = "https://api.github.com"


def gh_headers():
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def query_github(min_stars, fetch_limit):
    """
    Return (total_count, [repo_full_names]).

    total_count is how many repos GitHub says match the criteria overall.
    The name list is capped by fetch_limit (and by GitHub's own 1000-result
    ceiling on search pagination), so it is a sample of the head of the
    corpus, not the whole thing.
    """
    if requests is None:
        print("[error] the 'requests' package is needed for --check-github. "
              "pip install requests --break-system-packages", file=sys.stderr)
        return None, []

    if not os.environ.get("GITHUB_TOKEN"):
        print("[warn] No GITHUB_TOKEN set — GitHub search is limited to "
              "10 requests/min. Export a token for a faster, fuller check.",
              file=sys.stderr)

    names, page, total = [], 1, None
    per_page = 100
    while len(names) < fetch_limit:
        params = {"q": f"language:HCL stars:>={min_stars}", "sort": "stars",
                  "order": "desc", "per_page": per_page, "page": page}
        try:
            r = requests.get(f"{GITHUB_API}/search/repositories",
                             headers=gh_headers(), params=params, timeout=30)
        except Exception as exc:
            print(f"[warn] GitHub request failed: {exc}", file=sys.stderr)
            break

        if r.status_code == 403:
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(reset - time.time(), 5)
            if wait > 120:
                print(f"[warn] rate limited for {wait:.0f}s — stopping early "
                      "with a partial list.", file=sys.stderr)
                break
            print(f"[rate-limit] sleeping {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
            continue
        if r.status_code == 422:
            # past GitHub's 1000-result pagination ceiling
            break
        if r.status_code != 200:
            print(f"[warn] GitHub returned HTTP {r.status_code}", file=sys.stderr)
            break

        payload = r.json()
        if total is None:
            total = payload.get("total_count")
        items = payload.get("items", [])
        if not items:
            break
        names.extend(it["full_name"] for it in items)
        if len(items) < per_page:
            break
        page += 1
        time.sleep(0.5)

    return total, names[:fetch_limit]


def show(title, names, limit, verbose):
    if not names:
        return
    print(f"\n  {title}:")
    shown = sorted(names) if verbose else sorted(names)[:limit]
    for n in shown:
        print(f"    {n}")
    if not verbose and len(names) > limit:
        print(f"    ... and {len(names) - limit} more (use --verbose to list all)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True,
                    help="The builder's --out-dir (holds manifest.json + dataset_features.csv)")
    ap.add_argument("--clones-dir", default=None,
                    help="Optional: the clone directory, to compute what's still pending")
    ap.add_argument("--verbose", action="store_true", help="List every repo name")
    ap.add_argument("--limit", type=int, default=10, help="Names to show per section")
    ap.add_argument("--save-pending", default=None,
                    help="Write the pending repo list to this file")
    ap.add_argument("--check-github", action="store_true",
                    help="Query GitHub to see how much of the corpus is covered")
    ap.add_argument("--min-stars", type=int, default=5,
                    help="Star filter to match your build command (default 5)")
    ap.add_argument("--fetch-limit", type=int, default=200,
                    help="How many GitHub repo names to enumerate (default 200)")
    ap.add_argument("--export", default=None,
                    help="Write a per-repo status table to this CSV")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_dir():
        print(f"[error] not a directory: {out_dir}", file=sys.stderr)
        sys.exit(1)

    done, have_manifest = load_manifest(out_dir)
    contributed, total_rows, have_csv = load_dataset(out_dir)
    available = load_available(args.clones_dir)

    contributed_set = {r for r, n in contributed.items() if n > 0}
    empty = done - contributed_set
    pending = (available - done) if available is not None else None

    # ---------------- summary ----------------
    print("=" * 62)
    print(f"  Dataset status — {out_dir}")
    print("=" * 62)

    if not have_manifest:
        print("\n  No manifest.json found — the builder hasn't run in this "
              "directory yet.")
    if not have_csv:
        print("  No dataset_features.csv found — no rows written yet.")

    print(f"\n  processed (in manifest):      {len(done)}")
    print(f"  produced rows:                {len(contributed_set)}")
    print(f"  processed but produced none:  {len(empty)}")
    if available is not None:
        print(f"  available in clones dir:      {len(available)}")
        print(f"  still pending:                {len(pending)}")
    print(f"\n  total resource rows:          {total_rows:,}")

    if contributed_set:
        avg = total_rows / len(contributed_set)
        print(f"  average rows per repo:        {avg:.1f}")

    if available is not None and available:
        pct = 100 * len(done & available) / len(available)
        bar_len = 30
        filled = int(bar_len * pct / 100)
        print(f"\n  progress: [{'#' * filled}{'.' * (bar_len - filled)}] {pct:.1f}%")

    # ---------------- detail ----------------
    if contributed:
        print("\n  top contributing repos:")
        for repo, n in contributed.most_common(args.limit):
            print(f"    {n:>7,}  {repo}")

    show("processed but produced NO rows (timeout / no .tf / no join match)",
         empty, args.limit, args.verbose)

    if pending:
        show("still pending", pending, args.limit, args.verbose)

    # repos in the CSV but not the manifest — shouldn't normally happen
    orphans = contributed_set - done
    if orphans:
        show("in dataset but NOT in manifest (manifest may be out of sync)",
             orphans, args.limit, args.verbose)

    # ---------------- GitHub corpus coverage ----------------
    gh_total, gh_names, gh_unprocessed = None, [], []
    if args.check_github:
        print("\n" + "-" * 62)
        print(f"  GitHub corpus (language:HCL, stars >= {args.min_stars})")
        print("-" * 62)
        gh_total, gh_names = query_github(args.min_stars, args.fetch_limit)

        if gh_total is None and not gh_names:
            print("\n  Could not reach GitHub — skipping this section.")
        else:
            gh_set = set(gh_names)
            gh_done = gh_set & done
            gh_unprocessed = sorted(gh_set - done)

            if gh_total is not None:
                print(f"\n  repos matching on GitHub (total):  {gh_total:,}")
            print(f"  enumerated in this check:         {len(gh_set):,}")
            print(f"    already through your pipeline:  {len(gh_done):,}")
            print(f"    NOT yet processed:              {len(gh_unprocessed):,}")

            if gh_set:
                pct = 100 * len(gh_done) / len(gh_set)
                bar = int(30 * pct / 100)
                print(f"\n  coverage of enumerated set: "
                      f"[{'#' * bar}{'.' * (30 - bar)}] {pct:.1f}%")

            if gh_total:
                overall = 100 * len(done) / gh_total
                print(f"  your {len(done)} processed repos are {overall:.2f}% "
                      f"of the {gh_total:,} matching repos on GitHub")

            show("on GitHub but NOT yet processed", gh_unprocessed,
                 args.limit, args.verbose)

            if gh_total and gh_total > len(gh_names):
                print(f"\n  [note] GitHub caps search pagination at 1,000 results, "
                      f"and this run enumerated {len(gh_names)}. The "
                      f"'{gh_total:,} total' is GitHub's own count of matches; "
                      "the unprocessed list above is only from the enumerated "
                      "sample. Raise --fetch-limit to enumerate more.")

    # ---------------- export ----------------
    if args.export:
        import csv as _csv
        universe = set(done) | set(contributed_set)
        if available:
            universe |= available
        if gh_names:
            universe |= set(gh_names)

        with open(args.export, "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["repo", "status", "rows", "in_manifest",
                        "cloned_locally", "on_github"])
            for repo in sorted(universe):
                n = contributed.get(repo, 0)
                is_done = repo in done
                if is_done and n > 0:
                    status = "processed_with_data"
                elif is_done:
                    status = "processed_no_data"
                elif available and repo in available:
                    status = "cloned_pending"
                else:
                    status = "not_processed"
                w.writerow([repo, status, n, int(is_done),
                            int(bool(available) and repo in available),
                            int(repo in set(gh_names))])
        print(f"\n  [saved] per-repo status table -> {args.export} "
              f"({len(universe)} repos)")

    if args.save_pending and pending:
        Path(args.save_pending).write_text("\n".join(sorted(pending)) + "\n")
        print(f"\n  [saved] pending list -> {args.save_pending}")

    # ---------------- guidance ----------------
    print()
    if pending:
        print(f"  {len(pending)} repos left. Re-run the same build command to "
              "resume — it skips what's already done.")
    elif available is not None:
        print("  All available repos processed.")
    if args.check_github and gh_unprocessed:
        print(f"  {len(gh_unprocessed)} enumerated GitHub repos are not yet in "
              "your pipeline. Raise --max-repos on the build command to take "
              "in more.")
    if empty:
        print(f"  {len(empty)} repos produced nothing. Common causes: Checkov "
              "timed out, the repo has no .tf files, or no resource addresses "
              "matched. Re-run with a larger --checkov-timeout to retry the "
              "timeouts (remove them from manifest.json first).")
    print()


if __name__ == "__main__":
    main()
