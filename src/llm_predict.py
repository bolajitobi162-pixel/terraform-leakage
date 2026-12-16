"""
llm_predict.py  (option 4 data generation)

Ask a large language model to judge each test-set resource (fail = at least one
policy issue, pass = none) from its raw Terraform block, then cache the verdicts:

    data/llm_predictions.csv  with columns  repo,file_path,resource,llm_pred  (0/1)

This is a zero-shot baseline: the LLM sees only the configuration block, never the
Checkov label. Compare it with the Random Forest using  extensions.py --step llm.

Prerequisites:
  * the test repositories cloned locally (same layout as build_tfsec_labels.py)
  * the test split file (data/test.csv) with repo,file_path,resource
  * an API key in the environment (ANTHROPIC_API_KEY) and the anthropic package,
    or adapt call_llm() for another provider.

Usage:
    python llm_predict.py --repos-dir /path/to/clones \
        --test ../data/test.csv --out ../data/llm_predictions.csv --model <model-id>

Caching: reruns skip resources already in --out, so you can stop and resume.
"""

import argparse
import os
import re
import sys
import pandas as pd

PROMPT = (
    "You are a cloud security reviewer. Decide whether the following Terraform "
    "resource block contains at least one security misconfiguration that a policy "
    "scanner such as Checkov would flag (for example public exposure, missing "
    "encryption, missing logging, over-broad permissions, or a hard-coded secret).\n"
    "Answer with exactly one word: FAIL if it has at least one such issue, or PASS "
    "if it does not.\n\nTerraform block:\n```\n{block}\n```\nAnswer:"
)


def extract_block(file_path, resource_address):
    """Return the raw text of `resource "<type>" "<name>" { ... }` by brace matching."""
    rtype, _, rname = resource_address.partition(".")
    try:
        text = open(file_path, encoding="utf-8", errors="ignore").read()
    except OSError:
        return None
    m = re.search(rf'resource\s+"{re.escape(rtype)}"\s+"{re.escape(rname)}"\s*\{{',
                  text)
    if not m:
        return None
    i = m.end() - 1  # at the opening brace
    depth, j = 0, i
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[m.start():j + 1]
        j += 1
    return None


def call_llm(block, model):
    """Return 1 (fail) or 0 (pass). Adapt this for another provider."""
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    msg = client.messages.create(
        model=model, max_tokens=5,
        messages=[{"role": "user", "content": PROMPT.format(block=block[:6000])}],
    )
    ans = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return 1 if "FAIL" in ans.upper() else 0


def repo_dir_for(repos_dir, repo):
    for c in (os.path.join(repos_dir, repo),
              os.path.join(repos_dir, repo.replace("/", "__")),
              os.path.join(repos_dir, repo.split("/")[-1])):
        if os.path.isdir(c):
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-dir", required=True)
    ap.add_argument("--test", default="../data/test.csv")
    ap.add_argument("--out", default="../data/llm_predictions.csv")
    ap.add_argument("--model", required=True, help="LLM model id")
    ap.add_argument("--limit", type=int, default=0, help="cap rows (0 = all)")
    args = ap.parse_args()

    test = pd.read_csv(args.test, usecols=["repo", "file_path", "resource"])
    if args.limit:
        test = test.head(args.limit)

    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = set(zip(prev["repo"], prev["file_path"], prev["resource"]))
        print(f"resuming: {len(done)} already cached")

    first = not os.path.exists(args.out)
    for n, (_, r) in enumerate(test.iterrows(), 1):
        key = (r["repo"], r["file_path"], r["resource"])
        if key in done:
            continue
        rd = repo_dir_for(args.repos_dir, r["repo"])
        block = None
        if rd is not None:
            fp = os.path.join(rd, str(r["file_path"]))
            block = extract_block(fp, r["resource"])
        pred = call_llm(block, args.model) if block else 0
        pd.DataFrame([{**dict(zip(["repo", "file_path", "resource"], key)),
                       "llm_pred": pred}]).to_csv(
            args.out, mode="a", header=first, index=False)
        first = False
        if n % 50 == 0:
            print(f"  {n} rows", file=sys.stderr)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
