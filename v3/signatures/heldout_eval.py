"""Evaluate the held-out rerun (heldout_rerun.py stamps) with the FROZEN signatures and FROZEN S7 classifier.

  python heldout_eval.py --stamps S/sigwork/stamps_ho --feat S/sigwork/features_ho.jsonl --dev-feat S/sigwork/features.jsonl
                         --lda results/s7_lda_frozen.json --out results/heldout_summary.json

Every AUC carries a 95% CI from 1000 bootstrap resamples (positives and nulls resampled independently; for the
nearest-neighbour matched AUC the positives are resampled with their matched null sets).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, rankdata, spearmanr

import eval_sigs as E

FEATS = {"S2 tangential ridge fraction": ("S2", "s2_tang_frac"), "S2 tangential ridge S/N": ("S2", "s2_tang_sn"),
         "S4 H0 tangential persistence": ("S4", "s4_h0_tang"), "S5 multi-segment collapse": ("S5", "s5_multi"),
         "S5 compression": ("S5", "s5_comp"), "S7 tangential/radial ratio": ("S7", "s7_tang_ratio")}
NB = 1000
TE_BINS = [(0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.51)]


def lda_scorer(path):
    m = json.loads(Path(path).read_text())
    mu, sd, w = np.array(m["mu"]), np.array(m["sd"]), np.array(m["w"])

    def f(r):
        x = np.log(np.array([r["feat"]["S7"][k] for k in m["keys"]]) + 1e-3)
        return float(((x - mu) / sd) @ w)
    return f


def ci(pos, neg, rng):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    a = [E.auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(NB)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def auc_ci(pos, neg, rng):
    return {"auc": E.auc(pos, neg), "ci": ci(pos, neg, rng), "n_pos": len(pos), "n_null": len(neg)}


def nn_matched(pos_r, neg_r, g, rng, k=5):
    """Each positive is compared only with its k nearest nulls in standardised (host F146 mag, core colour)."""
    P = np.array([[r["host_mag"], r["host_colour"]] for r in pos_r], float)
    N = np.array([[r["host_mag"], r["host_colour"]] for r in neg_r], float)
    s = np.nanstd(np.vstack([P, N]), 0) + 1e-9
    gp, gn = np.array([g(r) for r in pos_r]), np.array([g(r) for r in neg_r])
    per = []
    for i in range(len(P)):
        d = np.hypot(*((N - P[i]) / s).T)
        nn = np.argsort(d)[:k]
        per.append(float(np.mean((gp[i] > gn[nn]) + 0.5 * (gp[i] == gn[nn]))))
    per = np.array(per)
    bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(NB)]
    return {"auc": float(per.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "k": k}


def paired(inj, hosts, g):
    hb = {(r["cell"], r["label"]): g(r) for r in hosts}
    d = np.array([g(r) - hb[(r["cell"], r["label"])] for r in inj if (r["cell"], r["label"]) in hb])
    return float(((d > 0) + 0.5 * (d == 0)).mean()) if d.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamps", required=True)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--dev-feat", required=True)
    ap.add_argument("--lda", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = E.compute(a.stamps, a.feat, ["S2", "S4", "S5", "S7"])
    dev = {}
    for l in Path(a.dev_feat).read_text().splitlines():
        r = json.loads(l)
        dev[(r["cell"], r["key"])] = r
    real = [r for r in dev.values() if r["type"] == "known"] + [r for r in recs if r["type"] == "known"]
    dev_nulls = [r for r in dev.values() if r["type"] in E.NULL_T and r["cell"] not in E.TRAIN]
    lda = lda_scorer(a.lda)
    G = {n: (lambda r, s=s, k=k: E.val(r, s, k)) for n, (s, k) in FEATS.items()}
    G["S7 LDA (frozen)"] = lda
    G["v1 arc S/N"] = lambda r: float((r.get("v1") or 0) or 0)
    by = lambda t: [r for r in recs if r["type"] == t]
    PB, HOSTS = by("ho_inj"), by("ho_host")
    NULLS = by("m_null") + by("v2_null_m")
    A = by("v2_inj")
    rng = np.random.default_rng(1)
    out = {"n": {t: len(by(t)) for t in ("ho_inj", "ho_host", "m_null", "v2_null_m", "v2_inj", "art_zero", "art_lowsn",
                                          "art_psfown")},
           "covariates": {"mag_ks_p": float(ks_2samp([r["host_mag"] for r in PB], [r["host_mag"] for r in NULLS]).pvalue),
                          "colour_ks_p": float(ks_2samp([r["host_colour"] for r in PB], [r["host_colour"] for r in NULLS]).pvalue),
                          "mag_med_pos_null": [float(np.median([r["host_mag"] for r in PB])), float(np.median([r["host_mag"] for r in NULLS]))],
                          "colour_med_pos_null": [float(np.median([r["host_colour"] for r in PB])), float(np.median([r["host_colour"] for r in NULLS]))]},
           "rows": {}}
    first_keys = {r["key"].replace("art_psfown", "hoinj") for r in by("art_psfown")}
    PB_sub = [r for r in PB if r["key"] in first_keys]
    v2 = lambda r: r.get("v2")
    for name, g in G.items():
        sn = [g(r) for r in NULLS]
        row = {"B_vs_matched": auc_ci([g(r) for r in PB], sn, rng), "B_nn_matched": nn_matched(PB, NULLS, g, rng),
               "leak_hosts_vs_matched": auc_ci([g(r) for r in HOSTS], sn, rng), "paired_B": paired(PB, HOSTS, g),
               "by_te": {}, "artefacts": {}}
        for lo, hi in TE_BINS:
            pp = [g(r) for r in PB if lo <= r["theta_e"] < hi]
            row["by_te"]["%.1f-%.1f" % (lo, hi)] = auc_ci(pp, sn, rng) if len(pp) >= 5 else {"n_pos": len(pp)}
        row["artefacts"]["same_injections_main"] = auc_ci([g(r) for r in PB_sub], sn, rng)
        for t in ("art_zero", "art_lowsn", "art_psfown"):
            row["artefacts"][t] = dict(auc_ci([g(r) for r in by(t)], sn, rng), paired_vs_host=paired(by(t), HOSTS, g))
        row["A_vs_matched"] = auc_ci([g(r) for r in A], sn, rng)
        w2 = [r for r in A + NULLS if v2(r) is not None]
        row["rho_v2"] = float(spearmanr([g(r) for r in w2], [v2(r) for r in w2])[0])
        row["rho_v1_B"] = float(spearmanr([g(r) for r in PB + NULLS], [float(r["v1"] or 0) for r in PB + NULLS])[0])
        row["real_vs_matched"] = {r["key"]: float((np.array(sn) >= g(r)).mean()) for r in real}
        row["real_vs_general_dev_nulls"] = {r["key"]: float((np.array([g(x) for x in dev_nulls]) >= g(r)).mean()) for r in real}
        out["rows"][name] = row
    # v2 on set A and rank-sum ensembles
    nv = [r for r in NULLS if v2(r) is not None]
    out["v2"] = {"A_vs_matched": auc_ci([v2(r) for r in A], [v2(r) for r in nv], rng), "n_null_with_v2": len(nv)}
    allr = A + nv
    R = {n: rankdata([g(r) for r in allr]) for n, g in G.items()}
    R["v2"] = rankdata([v2(r) for r in allr])
    n = len(A)
    combos = {"v2+S2+S4": ["v2", "S2 tangential ridge fraction", "S4 H0 tangential persistence"],
              "v2+S2+S4+S7": ["v2", "S2 tangential ridge fraction", "S4 H0 tangential persistence", "S7 LDA (frozen)"],
              "v2+S2+S4+S5": ["v2", "S2 tangential ridge fraction", "S4 H0 tangential persistence", "S5 multi-segment collapse"],
              "S2+S4": ["S2 tangential ridge fraction", "S4 H0 tangential persistence"],
              "S2+S4+S7": ["S2 tangential ridge fraction", "S4 H0 tangential persistence", "S7 LDA (frozen)"]}
    out["ranksum_setA"] = {}
    for cname, ks in combos.items():
        c = sum(R[k] for k in ks)
        out["ranksum_setA"][cname] = auc_ci(c[:n], c[n:], rng)
    allb = PB + NULLS
    RB = {nm: rankdata([g(r) for r in allb]) for nm, g in G.items()}
    out["ranksum_setB"] = {}
    for cname, ks in combos.items():
        if "v2" in ks:
            continue
        c = sum(RB[k] for k in ks)
        out["ranksum_setB"][cname] = auc_ci(c[:len(PB)], c[len(PB):], rng)
    out["sec_per_host"] = {s: float(np.mean([r["feat"][s]["_sec"] for r in recs])) for s in ("S2", "S4", "S5", "S7")}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    f = lambda d: "%.3f [%.3f, %.3f]" % (d["auc"], d["ci"][0], d["ci"][1]) if d.get("auc") is not None else "-"
    print(json.dumps({"n": out["n"], "covariates": out["covariates"]}))
    print("| feature | B vs matched | B NN-matched | leak (hosts vs matched) | paired | set A (v2 inj) vs matched | rho v2 | rho v1 |")
    for nm, r in out["rows"].items():
        print("| %s | %s | %s | %s | %.3f | %s | %.2f | %.2f |" % (nm, f(r["B_vs_matched"]), f(r["B_nn_matched"]),
              f(r["leak_hosts_vs_matched"]), r["paired_B"] or 0, f(r["A_vs_matched"]), r["rho_v2"], r["rho_v1_B"]))
    print("v2 set A vs matched:", f(out["v2"]["A_vs_matched"]), "nulls with v2", out["v2"]["n_null_with_v2"])
    print("\n| feature | theta_E bins (B) | artefact: same 60 inj | zero flux (paired) | low S/N (paired) | own-cell PSF (paired) |")
    for nm, r in out["rows"].items():
        bt = " / ".join("%.2f" % x["auc"] if x.get("auc") is not None else "-" for x in r["by_te"].values())
        ar = r["artefacts"]
        print("| %s | %s | %s | %s (%.2f) | %s (%.2f) | %s (%.2f) |" % (nm, bt, f(ar["same_injections_main"]),
              f(ar["art_zero"]), ar["art_zero"]["paired_vs_host"] or 0, f(ar["art_lowsn"]), ar["art_lowsn"]["paired_vs_host"] or 0,
              f(ar["art_psfown"]), ar["art_psfown"]["paired_vs_host"] or 0))
    print("\nrank-sum set A (v2 injections vs matched nulls with v2):")
    for c, d in out["ranksum_setA"].items():
        print("  %s %s" % (c, f(d)))
    print("rank-sum set B:")
    for c, d in out["ranksum_setB"].items():
        print("  %s %s" % (c, f(d)))
    print("\nreal lenses: fraction of matched nulls >= lens (general dev nulls in brackets)")
    for nm, r in out["rows"].items():
        print("  %s: %s" % (nm, "; ".join("%s %.2f (%.2f)" % (k, v, r["real_vs_general_dev_nulls"][k]) for k, v in r["real_vs_matched"].items())))
    print("sec/host", out["sec_per_host"])


if __name__ == "__main__":
    main()
