"""D8: rescore the frozen v2.0 TRAINING records with the v2.2 cascade, and derive / freeze T.

Usage:
  python rerun_v22.py score --data DIR --cache DIR --cell CELL --src train_CELL.jsonl --out OUT.jsonl --types nulls|inj
  python rerun_v22.py derive OUT_nulls_A.jsonl OUT_nulls_B.jsonl
Score mode re-uses each source record's host position (and, for injections, re-renders the recorded truth
with the recorded generator so the stamps are identical). Known lenses are never scored here. Resumable by key.
Derive mode applies D8 rule T1: smallest T on T_GRID_D8 with training non-lens detected rate <= FAR_MAX_D8.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import v2core as V

T_GRID_D8 = [10, 20, 30, 50, 80, 120, 200, 300, 500, 1000, 1500, 2000, 3000, 5000, 10000]
FAR_MAX_D8 = 0.02
SEEDS = {"train": 20261214, "heldout": 20261215}


def jdump(o):
    return json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def score(a):
    import inject_v2 as I
    ctx = V.CellContext(a.data, a.cell, cache_dir=a.cache)
    want = {"nulls": ("null_matched", "null_all"), "inj": ("inj",)}[a.types]
    src = [json.loads(l) for l in Path(a.src).read_text().splitlines() if l.strip()]
    src = [r for r in src if r["type"] in want and r["cell"] == a.cell]
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.read_text().splitlines() if l.strip()}
    psfs = None
    if a.types == "inj":
        psfs, _ = I.partner_psf(ctx, a.cache)
        cx, cy = int(a.cell[-5:-3]), int(a.cell[-2:])
        cat_label = {int(l): k for k, l in enumerate(ctx.cat["label"])}
    fh = open(out, "a")
    t0 = time.time()
    for n, r in enumerate(src):
        if r["key"] in done:
            continue
        x, y = r["host"]["x"], r["host"]["y"]
        kw = {}
        if a.types == "inj":
            _, i, te, rep = r["key"].split(":")
            i, te, rep = int(i), float(te), int(rep)
            assert cat_label.get(r["host"]["label"]) == i
            r2 = np.random.default_rng([SEEDS[r["split"]], cx, cy, i, int(te * 10), rep])
            stamps, p, _ = I.injection_for_host(ctx, i, te, r2, psfs)
            assert abs(p["theta_e"] - r["truth"]["theta_e"]) < 1e-9 and abs(p["qm"] - r["truth"]["qm"]) < 1e-9
            kw["inject"] = stamps
        c = V.cascade(ctx, x, y, **kw)
        rec = {"key": r["key"], "type": r["type"], "cell": a.cell, "split": r["split"], "host": r["host"],
               "cascade": c, "decision_T1000": V.decide_cascade(c)}
        if a.types == "inj":
            rec["truth"] = r["truth"]
        fh.write(jdump(rec) + "\n")
        fh.flush()
        e = c["ensemble"] or {}
        print("%d/%d %s s1=%s gated=%s ens=%s (%.0f s)" % (n + 1, len(src), r["key"], c["stage1"].get("score"),
                                                            c["gated"], e.get("score"), time.time() - t0), flush=True)
    fh.close()


def derive(files):
    recs = []
    for f in files:
        recs += [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r["type"] in ("null_matched", "null_all") and r["split"] == "train"]
    n = len(recs)
    rates = {}
    for T in T_GRID_D8:
        k = sum(V.decide_cascade(r["cascade"], T=T)["detected"] for r in recs)
        rates[T] = (k, n, k / n if n else None)
    ok = [T for T in T_GRID_D8 if rates[T][2] is not None and rates[T][2] <= FAR_MAX_D8]
    T = ok[0] if ok else T_GRID_D8[-1]
    here = Path(__file__).parent
    out = {"rule": "D8 T1", "n_nulls": n, "T": T, "calibrated": bool(ok),
           "rates": {str(t): list(v) for t, v in rates.items()},
           "conf_rate_Tc500": sum(V.decide_cascade(r["cascade"])["confirmed"] for r in recs) / n if n else None,
           "gated": sum(bool(r["cascade"]["gated"]) for r in recs),
           "ensemble_scores_sorted_desc": sorted([r["cascade"]["ensemble"]["score"] for r in recs
                                                  if r["cascade"]["gated"] and r["cascade"]["ensemble"]
                                                  and r["cascade"]["ensemble"].get("score") is not None],
                                                 reverse=True)[:10],
           "sha256": {Path(f).name: sha(f) for f in files} | {"v2core.py": sha(here / "v2core.py"),
                                                              "rerun_v22.py": sha(here / "rerun_v22.py")},
           "version": V.VERSION}
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--data", required=True)
    s.add_argument("--cache", required=True)
    s.add_argument("--cell", required=True)
    s.add_argument("--src", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--types", choices=["nulls", "inj"], required=True)
    d = sub.add_parser("derive")
    d.add_argument("files", nargs="+")
    a = ap.parse_args()
    score(a) if a.cmd == "score" else derive(a.files)


if __name__ == "__main__":
    sys.exit(main())
