"""Apply the Ops rule (set in advance, relayed by the lead 11 Dec) to the paired v1 / v1.2 measurement.

Rule: the rerun uses v1.2 if v1 keeps < 90% of injected arc light (median retention over the injections), OR v1.2 has
higher recall at matched false alarms beyond the 95% interval overlap; otherwise v1 stays.
Matched false alarms: v1 keeps its frozen cuts (calibration/cuts.json); v1.2 keeps every cut except T, which is set to
the smallest T whose null rate on the SAME validation null positions is <= v1's recorded validation rate 0.01875.

Usage: python decide.py --val PREFIX [PREFIX ...] [--train PREFIX ...] --out FILE
(files PREFIX_v1.json, PREFIX_v12.json from compare.py; several prefixes are merged cell by cell).
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import select_cuts as S     # noqa: E402  (read-only)
import validate as VAL      # noqa: E402  (read-only: upper95)

V1_VAL_NULL = 0.01875
CUTS = json.load(open(HERE.parent / "calibration" / "cuts.json"))["cuts"]
T_GRID = sorted(set(list(range(10, 200, 2)) + list(range(200, 2001, 10))))


def cp_interval(k, n, conf=0.95):
    """Two-sided Clopper-Pearson interval (bisection, stdlib)."""
    a = (1 - conf) / 2

    def cdf(p, kk):
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(kk + 1))
    if n == 0:
        return 0.0, 1.0
    lo = 0.0
    if k > 0:
        l_, h_ = 0.0, k / n
        for _ in range(60):
            m = (l_ + h_) / 2
            l_, h_ = (m, h_) if 1 - cdf(m, k - 1) < a else (l_, m)
        lo = l_
    hi = 1.0
    if k < n:
        l_, h_ = k / n, 1.0
        for _ in range(60):
            m = (l_ + h_) / 2
            l_, h_ = (m, h_) if cdf(m, k) > a else (l_, m)
        hi = h_
    return lo, hi


def pooled(f, cuts):
    n = h = 0
    for cell in f["cells"].values():
        for r in cell["injection"]:
            n += 1
            h += any(S.passes(a, cuts) and not a["preexisting"] for a in r["matched"])
    return h, n


def retention(f):
    v = np.array([r["retention"] for c in f["cells"].values() for r in c["injection"] if r["retention"] is not None])
    return dict(n=int(v.size), median=float(np.median(v)), mean=float(np.mean(v)),
                p16=float(np.percentile(v, 16)), p84=float(np.percentile(v, 84)),
                frac_below_0p9=float(np.mean(v < 0.9)))


def merged(prefixes, v):
    out = None
    for p in prefixes:
        f = json.load(open(p + "_%s.json" % v))
        if out is None:
            out = f
        else:
            out["cells"].update(f["cells"])
    return out


def summary(prefixes):
    f1 = merged(prefixes, "v1")
    f2 = merged(prefixes, "v12")
    out = {"cells": sorted(f1["cells"]), "retention": {"v1": retention(f1), "v12": retention(f2)},
           "retention_per_cell": {c: {"v1": retention({"cells": {c: f1["cells"][c]}}),
                                      "v12": retention({"cells": {c: f2["cells"][c]}})} for c in f1["cells"]}}
    n1, o1, g1, nn = S.evaluate([f1], CUTS)
    h1, n_1 = pooled(f1, CUTS)
    chosen = None
    for T in T_GRID:
        c = dict(CUTS, T=T)
        nr, _, _, _ = S.evaluate([f2], c)
        if nr <= V1_VAL_NULL:
            chosen = T
            break
    c2 = dict(CUTS, T=chosen)
    n2, o2, g2, _ = S.evaluate([f2], c2)
    h2, n_2 = pooled(f2, c2)
    ci1, ci2 = cp_interval(h1, n_1), cp_interval(h2, n_2)
    out["matched"] = {
        "n_null": nn,
        "v1": {"cuts": CUTS, "null_rate": n1, "null_upper95": VAL.upper95(round(n1 * nn), nn), "recall": h1 / n_1,
               "hits": h1, "n_inj": n_1, "recall_ci95": ci1, "objective": o1},
        "v12": {"cuts": c2, "null_rate": n2, "null_upper95": VAL.upper95(round(n2 * nn), nn), "recall": h2 / n_2,
                "hits": h2, "n_inj": n_2, "recall_ci95": ci2, "objective": o2},
        "v12_beats_v1_beyond_overlap": bool(ci2[0] > ci1[1]),
        "v1_beats_v12_beyond_overlap": bool(ci1[0] > ci2[1]),
    }
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    val = summary(a.val)
    res = {"validation": val}
    if a.train:
        res["training_retention"] = {v: retention(merged(a.train, v)) for v in ("v1", "v12")}
    r1 = val["retention"]["v1"]["median"]
    cond_a = r1 < 0.90
    cond_b = val["matched"]["v12_beats_v1_beyond_overlap"]
    res["rule"] = "v1.2 if v1 median retention < 0.90 OR v1.2 recall CI-lower > v1 recall CI-upper at matched null"
    res["cond_v1_retention_below_0p90"] = bool(cond_a)
    res["cond_v12_recall_higher_beyond_ci"] = bool(cond_b)
    res["decision"] = "v1.2" if (cond_a or cond_b) else "v1"
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
