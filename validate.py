"""Score a detector version on feature files (training or validation) and append one line to versions.jsonl.
Usage: python validate.py --version v1 --cuts calibration/cuts.json --train f1.json f2.json --val v1.json ...
"""
import argparse
import json
import subprocess
from pathlib import Path

import select_cuts as S

HERE = Path(__file__).resolve().parent


def upper95(k, n):
    """One-sided 95% Clopper-Pearson upper limit (bisection, stdlib only)."""
    from math import comb
    if n == 0:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if cdf > 0.05 else (lo, p)
    return hi


def score(files, cuts):
    null, obj, grid, nnull = S.evaluate(files, cuts)
    return {"null_rate": null, "null_n": nnull, "null_upper95": upper95(round(null * nnull), nnull),
            "objective": obj, "grid": {"%.1f|%.1f" % k: [v[1], v[0]] for k, v in sorted(grid.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--cuts", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    cuts = json.load(open(a.cuts))["cuts"]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    rec = {"version": a.version, "commit": commit, "cuts": cuts, "note": a.note,
           "train": score([json.load(open(f)) for f in a.train], cuts),
           "validation": score([json.load(open(f)) for f in a.val], cuts)}
    with open(HERE / "versions.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    for k in ("train", "validation"):
        r = rec[k]
        print("%-10s null=%.4f (n=%d, 95%%UL %.4f) recall_obj=%.3f" % (k, r["null_rate"], r["null_n"], r["null_upper95"], r["objective"]))


if __name__ == "__main__":
    main()
