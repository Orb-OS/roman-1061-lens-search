"""Evaluate detector v2 runs (run_v2.py JSONL) by the rules pre-stated in PREDECLARATION_v2.md.

  python evaluate_v2.py --train a.jsonl b.jsonl [--heldout c.jsonl ...] [--T 50] [--out summary.json]
                        [--append-version --note "..."]

Without --T, T (the Delta-BIC detection threshold) is chosen on the TRAINING non-lens hosts only (rule T1).
--append-version appends one line to ../versions.jsonl in the v1 field layout (version, commit, cuts, note,
train{null_rate, null_n, null_upper95, objective, grid}, validation{...}) plus v2 fields.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

import v2core as V

HERE = Path(__file__).resolve().parent
TE_GRID = [0.5, 0.8, 1.2, 1.8, 2.5]
MAG_BINS = [(21.5, 22.5), (22.5, 23.5), (23.5, 24.5), (24.5, 25.0)]
T_GRID = [10, 20, 30, 50, 80, 120, 200, 300, 500, 1000]
FAR_MAX = 0.02
TE_TOL = 0.30
FIT_EDGES = [0.0, 0.63, 0.98, 1.47, 2.12, 99.0]      # fitted-theta_E bins around the grid values (geometric midpoints)
NULL_TYPES = ("null_matched", "null_all")


def upper95(k, n):
    from math import comb
    if n == 0:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if cdf > 0.05 else (lo, p)
    return hi


def load(files):
    recs = []
    for f in files:
        for line in Path(f).read_text().splitlines():
            if line.strip():
                recs.append(json.loads(line))
    return recs


CFG = {"Tc": None, "rule": None}      # confirmation threshold and rule (rule C1), set in main()


def dec(res, T):
    """Detected at T; confirmed at the rule-C1 (Tc, rule) pair."""
    d = V.decide(res, T)
    c = V.decide(res, CFG["Tc"] if CFG["Tc"] is not None else T, CFG["rule"])
    return {"detected": d["detected"], "confirmed": c["confirmed"]}


def recovered(rec, T, level):
    d = dec(rec["res"], T)
    te = rec["res"].get("theta_e")
    tr = rec["truth"]["theta_e"]
    return bool(d[level] and te is not None and abs(te - tr) <= TE_TOL * tr)


def mag_bin(m):
    for i, (lo, hi) in enumerate(MAG_BINS):
        if lo <= m < hi or (i == len(MAG_BINS) - 1 and m == hi):
            return i
    return None


def recall_tables(recs, T):
    inj = [r for r in recs if r["type"] == "inj" and r["res"].get("status") == "ok"]
    out = {}
    for level in ("detected", "confirmed"):
        grid, pooled, bright = {}, {}, {}
        for r in inj:
            te = r["truth"]["theta_e"]
            mb = mag_bin(r["truth"]["mag_f146"])
            hit = recovered(r, T, level)
            key = "%.1f|%.1f-%.1f" % (te, *MAG_BINS[mb])
            k, n = grid.get(key, (0, 0))
            grid[key] = (k + hit, n + 1)
            k, n = pooled.get(te, (0, 0))
            pooled[te] = (k + hit, n + 1)
            if r["truth"]["mag_f146"] < 23.5:
                k, n = bright.get(te, (0, 0))
                bright[te] = (k + hit, n + 1)
        out[level] = {"grid": {k: list(v) for k, v in sorted(grid.items())},
                      "pooled": {"%.1f" % k: list(v) for k, v in sorted(pooled.items())},
                      "bright_lt_23p5": {"%.1f" % k: list(v) for k, v in sorted(bright.items())}}
    # theta_E recovery among detections
    bias = {}
    for te in TE_GRID:
        v = [r["res"]["theta_e"] / te for r in inj if r["truth"]["theta_e"] == te and dec(r["res"], T)["detected"]]
        bias["%.1f" % te] = {"n": len(v), "median_ratio": float(np.median(v)) if v else None,
                             "frac_within_30pct": float(np.mean([abs(x - 1) <= TE_TOL for x in v])) if v else None}
    out["theta_e_recovery_detected"] = bias
    return out


def far(recs, T):
    res = {}
    nulls = [r for r in recs if r["type"] in NULL_TYPES and r["res"].get("status") == "ok"]
    for pop in NULL_TYPES + ("pooled",):
        sel = [r for r in nulls if pop == "pooled" or r["type"] == pop]
        n = len(sel)
        dk = sum(dec(r["res"], T)["detected"] for r in sel)
        ck = sum(dec(r["res"], T)["confirmed"] for r in sel)
        bins = []
        for lo, hi in zip(FIT_EDGES[:-1], FIT_EDGES[1:]):
            bins.append(sum(dec(r["res"], T)["confirmed"] and lo <= (r["res"].get("theta_e") or -1) < hi
                            for r in sel))
        res[pop] = {"n": n, "detected": dk, "detected_rate": dk / max(n, 1), "detected_ul95": upper95(dk, n),
                    "confirmed": ck, "confirmed_rate": ck / max(n, 1), "confirmed_ul95": upper95(ck, n),
                    "confirmed_by_fitted_theta_e_bin": bins, "fit_edges": FIT_EDGES}
    return res


def choose_T(train_recs):
    nulls = [r for r in train_recs if r["type"] in NULL_TYPES and r["res"].get("status") == "ok"]
    rates = {}
    for T in T_GRID:
        rates[T] = sum(V.decide(r["res"], T)["detected"] for r in nulls) / max(len(nulls), 1)
    ok = [T for T in T_GRID if rates[T] <= FAR_MAX]
    if ok:
        return ok[0], True, rates
    return T_GRID[-1], False, rates


RULE_ORDER = ["Rd", "Rc", "Rb", "Ra"]       # strictest first (ties go to the stricter rule)


def choose_confirm(train_recs):
    """Rule C1: over T in {0} + T_GRID and rules Ra-Rd, maximise mean confirmed recall (theta_E within 30%) over
    theta_E 0.8-2.5" (pooled magnitudes) subject to a pooled training non-lens confirmed rate <= 2%. Ties go to
    the stricter rule, then the higher T. If nothing qualifies, the lowest-rate pair is used (uncalibrated)."""
    nulls = [r for r in train_recs if r["type"] in NULL_TYPES and r["res"].get("status") == "ok"]
    inj = [r for r in train_recs if r["type"] == "inj" and r["res"].get("status") == "ok"]
    rows = []
    for rule in RULE_ORDER:
        for T in [0] + T_GRID:
            far_ = sum(V.decide(r["res"], T, rule)["confirmed"] for r in nulls) / max(len(nulls), 1)
            recs = []
            for te in (0.8, 1.2, 1.8, 2.5):
                sel = [r for r in inj if r["truth"]["theta_e"] == te]
                recs.append(np.mean([V.decide(r["res"], T, rule)["confirmed"]
                                     and abs((r["res"].get("theta_e") or -9) - te) <= TE_TOL * te for r in sel])
                            if sel else 0.0)
            rows.append({"rule": rule, "T": T, "far": far_, "recall": float(np.mean(recs))})
    ok = [r for r in rows if r["far"] <= FAR_MAX]
    if ok:
        best = sorted(ok, key=lambda r: (-r["recall"], RULE_ORDER.index(r["rule"]), -r["T"]))[0]
        return best, True, rows
    return sorted(rows, key=lambda r: (r["far"], -r["recall"]))[0], False, rows


def confirmable_range(tabs, fa, which="pooled"):
    """Rule CR (PREDECLARATION_v2.md): smallest grid theta_E such that confirmed recall >= 50% at it and every larger
    grid value, AND the non-lens confirmed false-alarm rate at fitted theta_E >= its bin edge is either <= 0.1x the
    rate at fitted theta_E < 0.98" (when that is > 0) or has a 95% upper limit <= 2%."""
    rec = tabs["confirmed"][which]
    p = fa["pooled"]
    n = p["n"]
    bins = p["confirmed_by_fitted_theta_e_bin"]
    small = sum(bins[:2]) / max(n, 1)
    rows = []
    chosen = None
    for i, te in enumerate(TE_GRID):
        ks = [rec.get("%.1f" % t, [0, 0]) for t in TE_GRID[i:]]
        rec_ok = all(nn > 0 and k / nn >= 0.5 for k, nn in ks)
        kf = sum(bins[i:])
        far_ge = kf / max(n, 1)
        far_ok = (small > 0 and far_ge <= 0.1 * small) or upper95(kf, n) <= 0.02
        rows.append({"theta_e": te, "recall": (rec.get("%.1f" % te, [0, 0])), "recall_ok_here_and_above": rec_ok,
                     "far_confirmed_ge": far_ge, "far_ul95": upper95(kf, n), "far_small": small, "far_ok": far_ok})
        if chosen is None and rec_ok and far_ok:
            chosen = te
    return {"theta_conf": chosen, "rows": rows, "recall_basis": which}


def summarise(recs, T):
    tabs = recall_tables(recs, T)
    fa = far(recs, T)
    det = tabs["detected"]["grid"]
    obj_keys = ["%.1f|%.1f-%.1f" % (te, *mb) for te in (0.8, 1.2, 1.8, 2.5) for mb in MAG_BINS[:2]]
    obj = float(np.mean([det[k][0] / det[k][1] for k in obj_keys if k in det and det[k][1] > 0])) if det else None
    known = [{"id": r["id"], "grade": r["grade"], "cell": r["cell"], "score": r["res"].get("score"),
              "theta_e": r["res"].get("theta_e"), "theta_e_sigma": r["res"].get("theta_e_sigma"),
              "decision": dec(r["res"], T),
              "checks": {k: (r["res"].get("checks", {}).get(k) or {}).get("result")
                         for k in ("counter", "colour", "tangential", "curvature")}}
             for r in recs if r["type"] == "known"]
    secs = [r["res"]["seconds"] for r in recs if "seconds" in r["res"]]
    secs_fit = [r["res"]["seconds"] for r in recs if r["res"].get("screened") is False]
    return {"T": T, "recall": tabs, "far": fa,
            "confirmable_pooled": confirmable_range(tabs, fa, "pooled"),
            "confirmable_bright": confirmable_range(tabs, fa, "bright_lt_23p5"),
            "objective_detected": obj, "known": known,
            "n_records": len(recs), "cells": sorted({r["cell"] for r in recs}),
            "seconds_per_host": {"mean_all": float(np.mean(secs)) if secs else None,
                                 "mean_fitted": float(np.mean(secs_fit)) if secs_fit else None,
                                 "p90_fitted": float(np.percentile(secs_fit, 90)) if secs_fit else None,
                                 "frac_screened": 1 - len(secs_fit) / max(len(secs), 1)}}


def fmt(s, title):
    L = ["## " + title, "", "Detection T (Delta BIC) = %s; confirmation: T = %s, rule %s; cells %s; records %d"
         % (s["T"], CFG["Tc"], CFG["rule"], ", ".join(s["cells"]), s["n_records"]), ""]
    for level in ("detected", "confirmed"):
        g = s["recall"][level]["grid"]
        L.append("Recall (%s; theta_E within 30%%), rows theta_E, columns lensed F146 AB:" % level)
        L.append("| theta_E | " + " | ".join("%.1f-%.1f" % mb for mb in MAG_BINS) + " | pooled |")
        L.append("|---" * (len(MAG_BINS) + 2) + "|")
        for te in TE_GRID:
            cells = []
            for mb in MAG_BINS:
                k, n = g.get("%.1f|%.1f-%.1f" % (te, *mb), (0, 0))
                cells.append("%d%% (%d/%d)" % (round(100 * k / n), k, n) if n else "-")
            k, n = s["recall"][level]["pooled"].get("%.1f" % te, (0, 0))
            cells.append("%d%% (%d/%d)" % (round(100 * k / n), k, n) if n else "-")
            L.append("| %.1f\" | " % te + " | ".join(cells) + " |")
        L.append("")
    for pop, v in s["far"].items():
        L.append("False alarms (%s, n=%d): detected %d (%.1f%%, 95%% UL %.1f%%); confirmed %d (%.1f%%, 95%% UL %.1f%%); "
                 "confirmed by fitted theta_E bin %s" % (pop, v["n"], v["detected"], 100 * v["detected_rate"],
                                                         100 * v["detected_ul95"], v["confirmed"],
                                                         100 * v["confirmed_rate"], 100 * v["confirmed_ul95"],
                                                         v["confirmed_by_fitted_theta_e_bin"]))
    L.append("")
    for k in ("confirmable_pooled", "confirmable_bright"):
        L.append("%s: theta_conf = %s" % (k, s[k]["theta_conf"]))
    L.append("Known lenses: " + json.dumps(s["known"]))
    L.append("Runtime: " + json.dumps(s["seconds_per_host"]))
    return "\n".join(L)


def split_block(s):
    g = s["recall"]["detected"]["grid"]
    p = s["far"]["pooled"]
    return {"null_rate": p["detected_rate"], "null_n": p["n"], "null_upper95": p["detected_ul95"],
            "objective": s["objective_detected"], "grid": g,
            "v2": {"confirmed_grid": s["recall"]["confirmed"]["grid"], "confirmed_pooled": s["recall"]["confirmed"]["pooled"],
                   "detected_pooled": s["recall"]["detected"]["pooled"], "far": s["far"],
                   "confirmable_pooled": s["confirmable_pooled"]["theta_conf"],
                   "confirmable_bright": s["confirmable_bright"]["theta_conf"], "known": s["known"],
                   "seconds_per_host": s["seconds_per_host"], "cells": s["cells"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--heldout", nargs="*", default=[])
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--Tc", type=float, default=None)
    ap.add_argument("--rule", default=None)
    ap.add_argument("--out")
    ap.add_argument("--append-version", action="store_true")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    tr = load(a.train)
    best, c_cal, c_rows = choose_confirm(tr)
    if a.rule:
        best = {"rule": a.rule, "T": a.Tc if a.Tc is not None else best["T"]}
    CFG["Tc"], CFG["rule"] = best["T"], best["rule"]
    print("Rule C1 confirmation: %s (calibrated=%s)" % (json.dumps(best), c_cal))
    if a.T is None:
        T, calibrated, rates = choose_T(tr)
    else:
        T, calibrated, rates = a.T, None, None
    st = summarise(tr, T)
    st["T_rule"] = {"calibrated": calibrated, "train_detected_rate_by_T": rates}
    st["C1"] = {"chosen": best, "calibrated": c_cal, "menu": c_rows}
    print(fmt(st, "TRAINING"))
    out = {"train": st}
    if a.heldout:
        sh = summarise(load(a.heldout), T)
        print()
        print(fmt(sh, "HELD-OUT"))
        out["heldout"] = sh
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    if a.append_version:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=HERE).stdout.strip()
        rec = {"version": V.VERSION, "commit": commit,
               "cuts": {"T_dbic": T, "confirm_T": CFG["Tc"], "confirm_rule": CFG["rule"], "decision": "v2core.decide", "theta_e_tol": TE_TOL, "eps": V.EPS,
                        "screen_sn": V.SCREEN_SN},
               "note": a.note, "train": split_block(st)}
        if a.heldout:
            rec["validation"] = split_block(out["heldout"])
        with open(HERE.parent / "versions.jsonl", "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        print("appended to versions.jsonl")


if __name__ == "__main__":
    main()
