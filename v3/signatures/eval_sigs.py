"""Compute S1-S7 on every stamp and evaluate them (PIXEL_SIGNATURES.md, Report).

  python eval_sigs.py --stamps DIR --feat FEATURES.jsonl [--sigs S1 S2 ...] --out SUMMARY.json [--md TABLE.md]

Sets (fixed before any score was seen):
  positives  = injections in the TRAINING cells 60y62, 63y64: v2's own grid injections ("inj", theta_E 0.5-2.5)
               and prior-drawn injections ("inj_prior", lognormal median 0.85", 0.3-2.5")
  nulls      = non-lens hosts in the HELD-OUT cells 61y59, 61y61, 62y57, 63y58 (v2's null hosts + extra) and in every
               other local non-training cell (extra); 8" ECLIPSE exclusion
  train nulls= non-lens hosts in the training cells (only used to fit the S7 LDA)
  real       = ECLIPSE lenses with local pixels ("known")
AUC = Mann-Whitney P(score_pos > score_null), ties 1/2; 95% CI from 1000 bootstrap resamples of both sets.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import sigs

TRAIN = {"054m53x60y62", "054m53x63y64"}
NULL_T = {"null_matched", "null_all", "null_extra"}
POS_T = {"inj", "inj_prior"}
TE_BINS = [(0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.51)]


def compute(stamps, feat, which):
    done = {}
    if Path(feat).exists():
        for l in Path(feat).read_text().splitlines():
            r = json.loads(l)
            done[(r["cell"], r["key"])] = r
    fh = open(feat, "a")
    for f in sorted(Path(stamps).glob("*.json")):
        if not f.with_suffix(".npz").exists():
            continue
        metas = json.loads(f.read_text())
        z = np.load(f.with_suffix(".npz"))
        arrs = {k: z[k] for k in z.files}
        for i, m in enumerate(metas):
            k = (m["cell"], m["key"])
            have = done.get(k, {}).get("feat", {})
            todo = [s for s in which if s not in have]
            if not todo:
                continue
            st = {kk: v[i] for kk, v in arrs.items()}
            t0 = time.time()
            p = sigs.Prep(st, m)
            tprep = time.time() - t0
            out = dict(have)
            for s in todo:
                t = time.time()
                r = sigs.ALL[s](p)
                r["_sec"] = time.time() - t
                out[s] = r
            rec = {"cell": m["cell"], "key": m["key"], "type": m["type"], "split": m.get("split"),
                   "theta_e": (m.get("truth") or {}).get("theta_e", m.get("theta_e_v2")), "mag": (m.get("truth") or {}).get("mag_f146"),
                   "label": m.get("label"), "id": m.get("id"), "v2": m.get("v2_score"),
                   "v1": (m.get("v1") or {}).get("max_sn_int"), "v1_pass": (m.get("v1") or {}).get("passes_v1"),
                   "host_mag": m.get("mag_f146"), "host_colour": m.get("colour"),
                   "prep_sec": tprep, "feat": out}
            done[k] = rec
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
    fh.close()
    # keep the last record per key
    return list(done.values())


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    r = rankdata(allv)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_ci(pos, neg, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    a = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def val(r, s, key):
    v = r["feat"].get(s, {}).get(key) if s in sigs.PRIMARY else None
    return float(v) if v is not None and np.isfinite(v) else 0.0


def evaluate(recs, features):
    pos = [r for r in recs if r["type"] in POS_T and r["cell"] in TRAIN]
    neg = [r for r in recs if r["type"] in NULL_T and r["cell"] not in TRAIN]
    real = [r for r in recs if r["type"] == "known"]
    out = {"n_pos": len(pos), "n_pos_grid": sum(r["type"] == "inj" for r in pos),
           "n_pos_prior": sum(r["type"] == "inj_prior" for r in pos), "n_null": len(neg), "rows": {}}
    getters = {f: (lambda r, s=s, k=k: val(r, s, k)) for f, (s, k) in features.items()}
    getters["v1_arc_sn"] = lambda r: float(r["v1"] or 0.0)
    for name, g in getters.items():
        sp, sn = [g(r) for r in pos], [g(r) for r in neg]
        row = {"auc": auc(sp, sn), "ci": auc_ci(sp, sn),
               "auc_grid": auc([g(r) for r in pos if r["type"] == "inj"], sn),
               "auc_prior": auc([g(r) for r in pos if r["type"] == "inj_prior"], sn), "by_te": {}}
        for lo, hi in TE_BINS:
            pp = [g(r) for r in pos if lo <= r["theta_e"] < hi]
            row["by_te"]["%.1f-%.1f" % (lo, hi)] = {"n": len(pp), "auc": auc(pp, sn)}
        sn_arr = np.array(sn)
        row["real"] = {r["key"]: {"score": g(r), "null_frac_ge": float((sn_arr >= g(r)).mean())} for r in real}
        everyone = pos + neg
        x = np.array([g(r) for r in everyone])
        v1 = np.array([float(r["v1"] or 0) for r in everyone])
        row["rho_v1"] = float(spearmanr(x, v1)[0])
        row["rho_v1_pos"] = float(spearmanr([g(r) for r in pos], [float(r["v1"] or 0) for r in pos])[0])
        w2 = [r for r in recs if r["v2"] is not None and (r["type"] in POS_T or r["type"] in NULL_T)]
        row["rho_v2"] = float(spearmanr([g(r) for r in w2], [r["v2"] for r in w2])[0])
        p2 = [r for r in pos if r["v2"] is not None]
        row["rho_v2_pos"] = float(spearmanr([g(r) for r in p2], [r["v2"] for r in p2])[0]) if len(p2) > 5 else None
        row["n_v2"] = len(w2)
        if name in features:
            s = features[name][0]
            row["sec_per_host"] = float(np.mean([r["feat"][s]["_sec"] for r in recs if s in r["feat"]]))
        out["rows"][name] = row
    # v2 baseline and rank-average combination on the subset with v2 scores (grid injections vs v2 held-out nulls)
    p2 = [r for r in pos if r["v2"] is not None]
    n2 = [r for r in neg if r["v2"] is not None]
    from scipy.stats import rankdata
    comb = {"n_pos": len(p2), "n_null": len(n2), "v2_auc": auc([r["v2"] for r in p2], [r["v2"] for r in n2])}
    allr = p2 + n2
    rv2 = rankdata([r["v2"] for r in allr])
    for name, g in getters.items():
        rx = rankdata([g(r) for r in allr])
        c = rv2 + rx
        comb[name] = {"alone": auc(rx[:len(p2)], rx[len(p2):]), "v2_plus": auc(c[:len(p2)], c[len(p2):])}
    out["v2_subset"] = comb
    return out


def lda_s7(recs):
    """S7 scattering coefficients -> Fisher LDA (ridge), fitted on training-cell injections with even host label vs
    training-cell nulls; scored on odd-label training-cell injections vs the held-out nulls."""
    def vec(r):
        f = r["feat"].get("S7", {})
        ks = sorted(k for k in f if k.startswith("s7_1_") or k.startswith("s7_2_"))
        return np.log(np.array([f[k] for k in ks]) + 1e-3), ks
    tr_p = [r for r in recs if r["type"] in POS_T and r["cell"] in TRAIN and (r["label"] or 0) % 2 == 0]
    te_p = [r for r in recs if r["type"] in POS_T and r["cell"] in TRAIN and (r["label"] or 0) % 2 == 1]
    tr_n = [r for r in recs if r["type"] in NULL_T and r["cell"] in TRAIN]
    te_n = [r for r in recs if r["type"] in NULL_T and r["cell"] not in TRAIN]
    if not (tr_p and te_p and tr_n and te_n):
        return None
    Xp = np.array([vec(r)[0] for r in tr_p])
    Xn = np.array([vec(r)[0] for r in tr_n])
    mu = np.concatenate([Xp, Xn]).mean(0)
    sd = np.concatenate([Xp, Xn]).std(0) + 1e-9
    Xp, Xn = (Xp - mu) / sd, (Xn - mu) / sd
    Sw = np.cov(Xp.T) + np.cov(Xn.T) + 1.0 * np.eye(Xp.shape[1])
    w = np.linalg.solve(Sw, Xp.mean(0) - Xn.mean(0))
    sc = lambda rs: [float(((vec(r)[0] - mu) / sd) @ w) for r in rs]
    real = [r for r in recs if r["type"] == "known"]
    sn = np.array(sc(te_n))
    model = {"keys": vec(tr_p[0])[1], "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "ridge": 1.0,
             "transform": "log(x + 1e-3), standardise, dot w",
             "fit_on": "training-cell injections with even host label vs training-cell nulls (dev run, 11 Dec)"}
    return {"_model": model,
            "n_train_pos": len(tr_p), "n_train_null": len(tr_n), "n_test_pos": len(te_p), "n_test_null": len(te_n),
            "auc": auc(sc(te_p), sn), "ci": auc_ci(sc(te_p), sn), "w": w.tolist(),
            "real": {r["key"]: float((sn >= sc([r])[0]).mean()) for r in real},
            "_score": dict(zip([r["key"] + "@" + r["cell"] for r in recs if "S7" in r["feat"]],
                               sc([r for r in recs if "S7" in r["feat"]])))}


def controls(recs, features, s7_scores=None):
    """Host-population control. The primary nulls are the general v1 host population; injections sit on red
    massive hosts, so a signature could separate HOST TYPE rather than arcs. Two controls:
      paired      P(score(host + injection) > score(same host, no injection)), v2's grid injections in the training
                  cells against their own uninjected null_matched host (same cell, same catalogue label)
      matched     grid injections vs held-out null_matched hosts only (same red-host selection as the injections)
      host_only   AUC of the uninjected matched hosts themselves vs the general held-out nulls (0.5 = no host-type
                  leakage; far from 0.5 = the primary AUC is partly host type)"""
    getters = {f: (lambda r, s=s, k=k: val(r, s, k)) for f, (s, k) in features.items()}
    getters["v1_arc_sn"] = lambda r: float(r["v1"] or 0.0)
    getters["v2_dbic"] = lambda r: float(r["v2"]) if r["v2"] is not None else np.nan
    if s7_scores:
        getters["S7 LDA (scattering)"] = lambda r: s7_scores.get(r["key"] + "@" + r["cell"], np.nan)
    base = {(r["cell"], r["label"]): r for r in recs if r["type"] == "null_matched" and r["cell"] in TRAIN}
    inj = [r for r in recs if r["type"] == "inj" and r["cell"] in TRAIN and (r["cell"], r["label"]) in base]
    mneg = [r for r in recs if r["type"] == "null_matched" and r["cell"] not in TRAIN]
    gneg = [r for r in recs if r["type"] in NULL_T and r["cell"] not in TRAIN]
    out = {"n_pairs": len(inj), "n_matched_null": len(mneg)}
    for name, g in getters.items():
        d = np.array([g(r) - g(base[(r["cell"], r["label"])]) for r in inj])
        d = d[np.isfinite(d)]
        hs = [g(base[k]) for k in base]
        out[name] = {"paired": float(((d > 0) + 0.5 * (d == 0)).mean()) if d.size else None,
                     "matched": auc([g(r) for r in inj], [g(r) for r in mneg]),
                     "host_only": auc([x for x in hs if np.isfinite(x)], [g(r) for r in gneg if np.isfinite(g(r))])}
    return out


FEATURES = {
    "S1 polar line peak (z vs shuffle)": ("S1", "s1_peak_z"), "S1 polar line peak (raw)": ("S1", "s1_peak"),
    "S2 tangential ridge S/N": ("S2", "s2_tang_sn"), "S2 tangential fraction": ("S2", "s2_tang_frac"),
    "S2 coherence length": ("S2", "s2_coh_len"),
    "S3 cross-band coherence t": ("S3", "s3_xband_t"), "S3 cross-band concentrated": ("S3", "s3_conc"),
    "S4 H0 tangential persistence": ("S4", "s4_h0_tang"), "S4 H1 ring bottleneck": ("S4", "s4_ring"),
    "S5 multi-segment collapse": ("S5", "s5_multi"), "S5 compression": ("S5", "s5_comp"),
    "S5 entropy gain": ("S5", "s5_entropy_gain"),
    "S6 counter-image score": ("S6", "s6_score"), "S6 counter S/N": ("S6", "s6_snB"), "S6 parity": ("S6", "s6_parity"),
    "S7 tangential/radial ratio": ("S7", "s7_tang_ratio"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamps", required=True)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--sigs", nargs="*", default=list(sigs.ALL))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = compute(a.stamps, a.feat, a.sigs)
    feats = {k: v for k, v in FEATURES.items() if v[0] in a.sigs}
    res = evaluate(recs, feats)
    l = lda_s7(recs) if "S7" in a.sigs else None
    if l:
        res["S7_lda"] = {k: v for k, v in l.items() if not k.startswith("_")}
    res["controls"] = controls(recs, feats, l["_score"] if l else None)
    res["prep_sec"] = float(np.mean([r["prep_sec"] for r in recs]))
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print("n_pos %d (grid %d, prior %d)  n_null %d  prep %.2fs" % (res["n_pos"], res["n_pos_grid"], res["n_pos_prior"],
                                                                 res["n_null"], res["prep_sec"]))
    print("| feature | AUC [95% CI] | grid | prior | te 0.3-0.6 | 0.6-1.0 | 1.0-1.5 | 1.5-2.5 | rho v1 | rho v2 | rho v2 (pos) | v2+X | s/host | real lenses: null frac >= |")
    v2a = res["v2_subset"]["v2_auc"]
    for name, r in res["rows"].items():
        bt = [r["by_te"][k]["auc"] for k in r["by_te"]]
        real = "; ".join("%s %.2f" % (k.split(":")[-2][-7:] if ":" in k else k, v["null_frac_ge"]) for k, v in r["real"].items())
        print("| %s | %.3f [%.3f, %.3f] | %.3f | %.3f | %s | %.2f | %.2f | %s | %.3f | %s | %s |" % (
            name, r["auc"], r["ci"][0], r["ci"][1], r["auc_grid"], r["auc_prior"],
            " | ".join("%.3f" % x if x is not None else "-" for x in bt), r["rho_v1"], r["rho_v2"],
            "%.2f" % r["rho_v2_pos"] if r["rho_v2_pos"] is not None else "-",
            res["v2_subset"][name]["v2_plus"], "%.2f" % r["sec_per_host"] if "sec_per_host" in r else "-", real))
    print("v2 alone on its subset (n_pos %d, n_null %d): AUC %.3f" % (res["v2_subset"]["n_pos"], res["v2_subset"]["n_null"], v2a))
    if "S7_lda" in res:
        l = res["S7_lda"]
        print("S7 LDA: AUC %.3f [%.3f, %.3f] (test pos %d, null %d); real lenses null frac >=: %s" % (
            l["auc"], l["ci"][0], l["ci"][1], l["n_test_pos"], l["n_test_null"], l["real"]))
    c = res["controls"]
    print("\nHost-population controls (pairs %d, matched held-out nulls %d)" % (c["n_pairs"], c["n_matched_null"]))
    print("| feature | paired P(inj > same host) | AUC vs matched nulls | host-only AUC (matched hosts vs general nulls) | alone on v2 subset |")
    for name, r in c.items():
        if isinstance(r, dict):
            f = lambda x: "%.3f" % x if x is not None else "-"
            alone = res["v2_subset"].get(name, {}).get("alone")
            print("| %s | %s | %s | %s | %s |" % (name, f(r["paired"]), f(r["matched"]), f(r["host_only"]), f(alone)))


if __name__ == "__main__":
    main()
