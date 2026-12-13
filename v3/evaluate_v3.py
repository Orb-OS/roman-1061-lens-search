"""Evaluate detector v3 against v1 and v2.2 by the rules in PREDECLARATION_v3.md.

  python evaluate_v3.py --train T1.jsonl T2.jsonl --prior PRIOR_FROZEN.json [--heldout H1.jsonl ...]
                        [--known K.jsonl] [--model MODEL.json [--reuse]] [--out summary.json]
                        [--append-version --note "..."]

v3 = ONE calibrated ensemble score (ensemble.py; Ops 11 Dec, no stacked AND-gates). It is fitted on the training 'fit'
third, calibrated and thresholded on the 'calib' third (non-lens rate <= 2%), and injection recall is reported on the
'eval' third (hosts disjoint). Held-out records are scored once with the frozen model (no refit). v3 confirmed = v3
detected AND v2.2 rule Rg confirmed.
v1 = passes_v1 (calibration/cuts.json, A2) inside v1's own host window (15 <= F146 <= 22): an injection on a host
outside it counts as not found by v1. v2.2 = v2core.decide_cascade at v2's T_DET / T_CONF (overridable).
"""
import argparse
import json
import subprocess
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3core as W          # noqa: E402
import v2core as V          # noqa: E402
import ensemble as EN       # noqa: E402
import inject_v3 as I3      # noqa: E402

TE_GRID = I3.THETA_GRID
TE_BINS = ((0.0, 0.6), (0.6, 0.8), (0.8, 1.2), (1.2, 9.0))
TE_TOL = 0.30
NULLS = EN.NULLS
V1_HOSTS = (15.0, 22.0)


def upper95(k, n):
    if n == 0:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if cdf > 0.05 else (lo, p)
    return hi


def load(files, drop_controls=False):
    out = []
    for f in files:
        out += [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
    if drop_controls:
        out = [r for r in out if not is_field_control(r)]
    return out


def split_known_nulls(recs, catdirs, known=None):
    """Null-host records (no injection) whose host lies within field_controls.MATCH_RADIUS_AS of a catalogued known
    lens are not false positives: returns (kept, known_matches, known-list status). ra/dec come from the cell's F146
    catalogue by label; a null host whose catalogue is missing raises (never silently kept)."""
    import glob
    import pyarrow.parquet as pq
    import field_controls as FCTL
    status = None
    if known is None:
        known, status = FCTL.load_known()
    pos = {}
    kept, matched = [], []
    for r in recs:
        if r.get("type") in EN.POS:
            kept.append(r)
            continue
        cell = r.get("cell")
        if cell not in pos:
            files = [f for d in catdirs for f in glob.glob(str(Path(d) / ("*%s_f146_cat.parquet" % cell)))]
            if not files:
                raise FileNotFoundError("no F146 catalogue for %s in %s" % (cell, catdirs))
            t = pq.read_table(files[0], columns=["label", "ra", "dec"]).to_pydict()
            pos[cell] = {int(l): (float(a), float(b)) for l, a, b in zip(t["label"], t["ra"], t["dec"])}
        ra, dec = pos[cell][int(r["host"]["label"])]
        k, s = FCTL.known_match({"ra": ra, "dec": dec}, known)
        if k is None:
            kept.append(r)
        else:
            r = dict(r)
            r.update(role=FCTL.KNOWN_ROLE, known_id=k["id"], known_sep_as=round(s, 3), known_source=k["source"],
                     match_radius_as=FCTL.MATCH_RADIUS_AS)
            matched.append(r)
    return kept, matched, status


def is_field_control(r):
    """A known-lens control (field_controls.py) never counts in a train/held-out FPR or recall tally; known_v3 records
    are loaded without this filter, so the lens is still scored as a known lens."""
    import field_controls as FCTL
    if r.get("type") == FCTL.ROLE or r.get("role") == FCTL.ROLE:
        return True
    lab = (r.get("host") or {}).get("label", r.get("label"))
    return lab is not None and FCTL.is_control({"cell": r.get("cell"), "label": lab})


def ok(r):
    return (r["res"].get("stage1") or {}).get("status") == "ok"


def te_ok(r):
    te = W.theta_e(r["res"])
    tr = r["truth"]["theta_e"]
    return te is not None and abs(te - tr) <= TE_TOL * tr


class Cfg:
    model = None
    v2 = {"T": V.T_DET, "Tc": V.T_CONF}


def det_v1(r):
    m = r["host"]["mag_f146"]
    return bool(r["v1"]["passes_v1"] and V1_HOSTS[0] <= m <= V1_HOSTS[1])


def dec_v2(r):
    return V.decide_cascade(r["res"], T=Cfg.v2["T"], Tc=Cfg.v2["Tc"])


def dec_v3(r, which=None):
    d = Cfg.model.detected(r, EN.top_frac_of(r), which)
    return {"detected": d, "confirmed": bool(d and dec_v2(r)["confirmed"])}


def found(r, level, which):
    """Injection found: decision at level AND (v2/v3) theta_E (ensemble median, else stage 1) within 30% of truth.
    v1 has one level and no theta_E; its host window applies."""
    if which == "v1":
        return det_v1(r) if level == "detected" else False
    d = dec_v3(r) if which == "v3" else dec_v2(r)
    return bool(d[level] and te_ok(r))


def flagged(r, level, which):
    if which == "v1":
        return bool(r["v1"]["passes_v1"]) if level == "detected" else False
    d = dec_v3(r) if which == "v3" else dec_v2(r)
    return bool(d[level])


# ---------------------------------------------------------------------------------------------------- tables
def recall_table(recs, half=None):
    inj = [r for r in recs if r["type"] in EN.POS and ok(r) and (half is None or r.get("half") == half)]
    out = {}
    for which in ("v1", "v2", "v3"):
        for level in ("detected", "confirmed"):
            if which == "v1" and level == "confirmed":
                continue
            row = {}
            grid = [r for r in inj if r["type"] == "inj"]
            for te in TE_GRID:
                s = [r for r in grid if abs(r["truth"]["theta_e"] - te) < 1e-6]
                row["%.2f" % te] = [int(sum(found(r, level, which) for r in s)), len(s)]
            real = [r for r in inj if r["type"] == "inj_real"]
            row["real_like_all"] = [int(sum(found(r, level, which) for r in real)), len(real)]
            for lo, hi in TE_BINS:
                s = [r for r in real if lo <= r["truth"]["theta_e"] < hi]
                row["real_like_%.1f-%.1f" % (lo, min(hi, 2.5))] = [int(sum(found(r, level, which) for r in s)), len(s)]
            out["%s_%s" % (which, level)] = row
    return out


def far_table(recs):
    out = {}
    for pop in NULLS + ("pooled",):
        s = [r for r in recs if ok(r) and (r["type"] == pop or (pop == "pooled" and r["type"] in NULLS))]
        row = {"n": len(s)}
        for which in ("v1", "v2", "v3"):
            for level in ("detected", "confirmed"):
                if which == "v1" and level == "confirmed":
                    continue
                ss = s if which != "v1" else [r for r in s if V1_HOSTS[0] <= r["host"]["mag_f146"] <= V1_HOSTS[1]]
                k = int(sum(flagged(r, level, which) for r in ss))
                row["%s_%s" % (which, level)] = [k, len(ss), k / max(len(ss), 1), upper95(k, len(ss))]
        out[pop] = row
    return out


def mcnemar(recs):
    """Paired v3 detected vs v1 on the eval-third injections (grid and real-like; exact one-sided)."""
    s = [r for r in recs if r["type"] in EN.POS and ok(r) and r.get("half") == "eval"]
    b = sum(found(r, "detected", "v3") and not found(r, "detected", "v1") for r in s)
    c = sum(found(r, "detected", "v1") and not found(r, "detected", "v3") for r in s)
    n = b + c
    p = sum(comb(n, i) for i in range(b, n + 1)) / 2 ** n if n else 1.0
    return {"v3_only": int(b), "v1_only": int(c), "p_one_sided": float(p), "n": len(s)}


def known_table(known, frozen):
    loo = {e["id"]: e["loo_top_fraction"] for e in frozen.get("ecl", [])}
    rows = []
    for k in known:
        row = {"id": k["id"], "grade": k["grade"], "status": k["status"], "cell": k.get("cell")}
        if k["status"] == "scored":
            tf = loo.get(k["id"], 1.0)
            r = {"res": k["res"], "v1": k["v1"], "host": {"mag_f146": k["prior_features"]["m146"],
                                                         "prior": {"top_frac": tf}}}
            s1 = k["res"]["stage1"]
            v3 = s1.get("v3") or {}
            e = k["res"].get("ensemble") or {}
            sc = Cfg.model.score(r, tf)
            row.update(source=k.get("source"), loo_top_frac=tf, in_top25=bool(tf < 0.25),
                       v3_score=sc, v3_posterior=Cfg.model.posterior(sc),
                       stage1_score=s1.get("score"), gated=k["res"].get("gated"), ensemble_score=e.get("score"),
                       theta_e=W.theta_e(k["res"]), counter_llr=e.get("counter_llr"),
                       cd_mf_sn=v3.get("cd_mf_sn"), cd_side=v3.get("cd_side"), cd_arc_dcol=v3.get("cd_arc_dcol"),
                       rival=(v3.get("rival") or {}).get("result"), parity=(v3.get("parity") or {}).get("result"),
                       dust=(v3.get("dust") or {}).get("result"),
                       v1=det_v1(r), v1_any_host=bool(k["v1"]["passes_v1"]), v2=dec_v2(r), v3=dec_v3(r))
        rows.append(row)
    ab = [r for r in rows if r["grade"] in ("A", "B") and r["status"] == "scored"]
    summ = {"n_AB_scored": len(ab), "AB_scored": [r["id"] for r in ab],
            "excluded_AB": [(r["id"], r["status"]) for r in rows if r["grade"] in ("A", "B") and r["status"] != "scored"],
            "v1_detected": sum(r["v1"] for r in ab),
            "v3_detected_and_top25": sum(r["v3"]["detected"] and r["in_top25"] for r in ab)}
    for which in ("v2", "v3"):
        summ[which + "_detected"] = sum(r[which]["detected"] for r in ab)
        summ[which + "_confirmed"] = sum(r[which]["confirmed"] for r in ab)
    return rows, summ


def runtime(recs):
    """Seconds per host: stage-1 v2 fit, colour channel, ports (gated only), ensemble (gated only), total."""
    s1 = [r["res"]["stage1"].get("v3", {}) for r in recs if ok(r)]
    v2 = [v.get("seconds_v2", 0.0) for v in s1]
    col = [v.get("seconds_colour", 0.0) for v in s1]
    po = [v.get("seconds_ports", 0.0) for v in s1]
    en = [((r["res"].get("ensemble") or {}).get("seconds") or 0.0) for r in recs if ok(r)]
    tot = [a + b + c + d for a, b, c, d in zip(v2, col, po, en)]
    f = lambda v: float(np.mean(v)) if v else None      # noqa: E731
    return {"n": len(tot), "mean_stage1_v2_s": f(v2), "mean_colour_s": f(col), "mean_ports_s": f(po),
            "mean_ensemble_s": f(en), "frac_gated": f([bool(r["res"].get("gated")) for r in recs if ok(r)]),
            "mean_total_s": f(tot), "p90_total_s": float(np.percentile(tot, 90)) if tot else None}


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def _hostkey(r):
    return (r.get("cell"), r["host"].get("label"))


def recall_bins_boot(recs, half="eval", nboot=2000, seed=20261220):
    """Recall (v3 detected AND theta_E within 30%) by real-like theta_E bin on the given third, with host-cluster
    bootstrap 95% CIs (a cluster = one host and all its injections)."""
    inj = [r for r in recs if r["type"] == "inj_real" and ok(r) and r.get("half") == half]
    rng = np.random.default_rng(seed)
    out = {}
    for lo, hi in TE_BINS + ((0.0, 9.0),):
        s = [r for r in inj if lo <= r["truth"]["theta_e"] < hi]
        name = "all" if (lo, hi) == (0.0, 9.0) else "%.1f-%.1f" % (lo, min(hi, 2.5))
        if not s:
            out[name] = {"k": 0, "n": 0}
            continue
        hosts = sorted({_hostkey(r) for r in s})
        by = {h: [found(r, "detected", "v3") for r in s if _hostkey(r) == h] for h in hosts}
        k = sum(sum(v) for v in by.values())
        n = sum(len(v) for v in by.values())
        bs = []
        for _ in range(nboot):
            pick = rng.integers(0, len(hosts), len(hosts))
            kk = sum(sum(by[hosts[i]]) for i in pick)
            nn = sum(len(by[hosts[i]]) for i in pick)
            bs.append(kk / nn if nn else np.nan)
        out[name] = {"k": int(k), "n": int(n), "n_hosts": len(hosts), "recall": k / n,
                     "ci95_host_boot": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}
    return out


def pack(ho):
    """Pack outputs (amendment A-2): P(lens) per held-out host, FPR at the frozen threshold with n and CP CI, the
    ranked list above threshold. P(lens) applies to the SAMPLED held-out hosts only (50 per cell), not every host."""
    m = Cfg.model
    rows = []
    for r in ho:
        if not ok(r):
            rows.append({"cell": r.get("cell"), "label": r["host"].get("label"), "type": r["type"], "status": "not ok"})
            continue
        sc = m.score(r, EN.top_frac_of(r))
        f = EN.features(r)
        rows.append({"cell": r.get("cell"), "label": r["host"].get("label"), "type": r["type"],
                     "x": r["host"].get("x"), "y": r["host"].get("y"), "mag_f146": r["host"].get("mag_f146"),
                     "prior_top_frac": EN.top_frac_of(r), "score": sc,
                     "p_lens_calib": float(1 / (1 + np.exp(-sc))), "p_lens_prev1e-3": m.posterior(sc),
                     "pass": bool(sc >= m.thr[m.use]), "v2_stability": f.get("v2_stab"),
                     "v2_ens_median_dbic": ((r["res"].get("ensemble") or {}).get("score")),
                     "s2": f.get("s2"), "s4": f.get("s4"), "cd_mf_sn": f.get("cd_mf")})
    okr = [x for x in rows if "score" in x]
    k = sum(x["pass"] for x in okr)
    n = len(okr)
    return {"note": "P(lens) applies to the sampled held-out hosts only (prior-top-25% and all-host samples), "
                    "not to every field host; the full-field ranked list is v2's ranked_v22.",
            "threshold": m.thr[m.use], "model_use": m.use,
            "fpr": {"k": k, "n": n, "rate": k / max(n, 1), "ci95_clopper_pearson": clopper_pearson(k, n)},
            "fpr_by_pop": {pop: (lambda kk, nn: {"k": kk, "n": nn, "ci95_clopper_pearson": clopper_pearson(kk, nn)})(
                sum(x["pass"] for x in okr if x["type"] == pop), sum(x["type"] == pop for x in okr)) for pop in NULLS},
            "above_threshold_ranked": sorted([x for x in okr if x["pass"]], key=lambda x: -x["score"]),
            "per_host": sorted(rows, key=lambda x: -x.get("score", -1e9))}


def beat(train_out, heldout_out, known_summ):
    """Rule BEAT (A9)."""
    m = train_out["mcnemar_eval"]
    a_ = m["p_one_sided"] < 0.05 and m["v3_only"] > m["v1_only"]
    b_ = heldout_out is not None and heldout_out["far"]["pooled"]["v3_detected"][3] <= 0.025
    c_ = known_summ is not None and known_summ["v3_detected_and_top25"] >= known_summ["v1_detected"]
    verdict = "yes" if (a_ and b_ and c_) else ("not shown" if m["v3_only"] + m["v1_only"] == 0 else "no")
    return {"a_mcnemar": bool(a_), "b_heldout_ul": bool(b_), "c_eclipse": bool(c_), "verdict": verdict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--prior", required=True, help="prior_frozen.json (ECLIPSE leave-one-out top fractions)")
    ap.add_argument("--heldout", nargs="*", default=[])
    ap.add_argument("--known")
    ap.add_argument("--catalogues", nargs="*", default=[],
                    help="dirs with the held-out cells' *_f146_cat.parquet: null hosts are cross-matched to the "
                         "catalogued known lenses (field_controls) and matches leave the held-out FPR")
    ap.add_argument("--model", help="write the fitted model here (or, with --reuse, load it)")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--v2-T", type=float, default=V.T_DET)
    ap.add_argument("--v2-Tc", type=float, default=V.T_CONF)
    ap.add_argument("--out")
    ap.add_argument("--append-version", action="store_true")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    Cfg.v2 = {"T": a.v2_T, "Tc": a.v2_Tc}
    frozen = json.loads(Path(a.prior).read_text())
    tr = load(a.train, drop_controls=True)
    if a.reuse and a.model and Path(a.model).exists():
        Cfg.model, rep = EN.load(a.model)
    else:
        Cfg.model, rep = EN.fit(tr, [e["loo_top_fraction"] for e in frozen["ecl"]])
        if a.model:
            EN.save(Cfg.model, rep, a.model)
    out = {"ensemble": rep, "v2_cfg": dict(Cfg.v2),
           "train": {"recall_eval": recall_table(tr, "eval"), "recall_calib": recall_table(tr, "calib"),
                     "far_eval": far_table([r for r in tr if r.get("half") == "eval"]), "far_all": far_table(tr),
                     "mcnemar_eval": mcnemar(tr), "runtime": runtime(tr), "n": len(tr)}}
    out["train"]["recall_real_bins_eval_boot"] = recall_bins_boot(tr, "eval")
    if a.heldout:
        ho = load(a.heldout, drop_controls=True)
        if a.catalogues:
            ho, ho_known, status = split_known_nulls(ho, a.catalogues)
            out["heldout_known_lenses"] = {
                "note": "null hosts within %.1f\" of a catalogued known lens (field_controls.split_field rule): "
                        "excluded from the held-out FPR, reported here as recovered known lenses (a recall result)"
                        % ho_known[0]["match_radius_as"] if ho_known else "none of the null hosts is a catalogued lens",
                "known_list_status": status,
                "rows": [{"key": r["key"], "cell": r.get("cell"), "label": r["host"]["label"], "known_id": r["known_id"],
                          "known_sep_as": r["known_sep_as"], "known_source": r["known_source"],
                          "v3_score": Cfg.model.score(r, EN.top_frac_of(r)),
                          "v3_detected": Cfg.model.detected(r, EN.top_frac_of(r))}
                         for r in ho_known]}
        out["pack"] = pack(ho)
        out["heldout"] = {"far": far_table(ho), "runtime": runtime(ho), "n": len(ho),
                          "cells": sorted({r.get("cell", "?") for r in ho}),
                          "n_injections": sum(r["type"] in EN.POS for r in ho)}
    if a.known:
        rows, summ = known_table(load([a.known]), frozen)
        out["known"] = {"rows": rows, "summary": summ}
    out["beat"] = beat(out["train"], out.get("heldout"), out.get("known", {}).get("summary"))
    print(json.dumps(out, indent=1, default=float))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    if a.append_version:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=HERE).stdout.strip()
        line = {"version": W.VERSION, "base": V.VERSION, "commit": commit, "ensemble": rep, "note": a.note,
                "train": out["train"], "validation": out.get("heldout"), "known": out.get("known", {}).get("summary"),
                "beat": out["beat"]}
        with open(HERE.parent / "versions.jsonl", "a") as f:
            f.write(json.dumps(line, default=float) + "\n")
        print("appended to versions.jsonl")


if __name__ == "__main__":
    main()
