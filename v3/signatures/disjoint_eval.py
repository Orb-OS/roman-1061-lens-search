"""Held-out rerun re-scored after the independent review of d962b390 (v3/PIXEL_SIGNATURES_REVIEW.md, M2, M3, H1, L2, L3).

Reads only existing feature files (no stamps, no refitting):
  python disjoint_eval.py --feat-ho S/sigwork/features_ho.jsonl --dev-feat S/sigwork/features.jsonl
                          --lda results/s7_lda_frozen.json --out results/heldout_disjoint.json

PRE-STATED (written before this script was run)
  M3 overlap: a held-out host is a "development null" if its (cell, label) appears as null_matched, null_all or
     null_extra in the development features file. The DISJOINT subset drops (a) every held-out null that was a
     development null and (b) every set-B injection (and its uninjected host and artefact injections) on a host that
     was a development null. Set A's 40 injection hosts are the 40 v2_null_m hosts, all of them development nulls, so
     set A has no disjoint-host subset: it is scored against disjoint nulls only and flagged.
  M2 CIs: host-clustered bootstrap, 2000 resamples. Each resample draws host clusters with replacement; a cluster
     carries every positive and null on that host (so injections on a host move together, and set A's injections
     move with their own uninjected host when it is a null). Every AUC, difference and stack uses this.
  NN-matched AUC: each positive compared with its k = 5 nearest nulls in standardised (F146 mag, core colour);
     the bootstrap resamples positive clusters AND nulls (null multiplicities weight the comparisons).
  Paired: P(score(injected) > score(same host uninjected)), ties 1/2; cluster CI over hosts; for the artefact
     runs also the count and a two-sided binomial p against 0.5.
  Stacks: score = sum over features of ECDF_ref(x), ECDF over the 120 held-out-rerun matched nulls (a fixed
     monotone transform; no weights, nothing fitted). AUCs on the disjoint subset; differences against the best
     single member with cluster CIs. Real-lens null fractions = fraction of the disjoint nulls >= the lens.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import eval_sigs as E

NB = 2000
SEED = 20261212
DEV_NULL_T = {"null_matched", "null_all", "null_extra"}
TE_BINS = [(0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.51)]
L013749_V2_WIDE = 26580.628965304157   # v2work/L013749_wide_ownpsf.jsonl (own-cell PSF v2 run)


def cid(r):
    return (r["cell"], r["label"] if r.get("label") is not None else r["key"])


def _auc(p, n):
    return E.auc(p, n) if len(p) and len(n) else np.nan


def cluster_boot(groups, stat, rng, nb=NB):
    """groups: dict cluster -> payload; stat(list_of_payloads) -> float or tuple. Returns percentile CIs."""
    keys = list(groups)
    vals = []
    for _ in range(nb):
        pick = [groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))]
        vals.append(stat(pick))
    v = np.array(vals, float)
    return np.nanpercentile(v, 2.5, axis=0), np.nanpercentile(v, 97.5, axis=0)


def auc_c(pos, neg, g, rng):
    """pos/neg: record lists; g: score function. Cluster bootstrap over hosts."""
    G = {}
    for r in pos:
        G.setdefault(cid(r), ([], []))[0].append(g(r))
    for r in neg:
        G.setdefault(cid(r), ([], []))[1].append(g(r))

    def st(pick):
        return _auc([x for p in pick for x in p[0]], [x for p in pick for x in p[1]])
    lo, hi = cluster_boot(G, st, rng)
    return {"auc": float(_auc([g(r) for r in pos], [g(r) for r in neg])), "ci": [float(lo), float(hi)],
            "n_pos": len(pos), "n_null": len(neg), "n_clusters": len(G)}


def diff_c(pos, neg, g1, g2, rng, pos2=None, neg2=None):
    """AUC(g1; pos, neg) - AUC(g2; pos2 or pos, neg2 or neg) on the same cluster resamples."""
    pos2, neg2 = pos2 if pos2 is not None else pos, neg2 if neg2 is not None else neg
    G = {}
    for i, (rs, g) in enumerate(((pos, g1), (neg, g1), (pos2, g2), (neg2, g2))):
        for r in rs:
            G.setdefault(cid(r), ([], [], [], []))[i].append(g(r))
    f = lambda pick: (_auc([x for p in pick for x in p[0]], [x for p in pick for x in p[1]])
                      - _auc([x for p in pick for x in p[2]], [x for p in pick for x in p[3]]))
    lo, hi = cluster_boot(G, f, rng)
    d = _auc([g1(r) for r in pos], [g1(r) for r in neg]) - _auc([g2(r) for r in pos2], [g2(r) for r in neg2])
    return {"diff": float(d), "ci": [float(lo), float(hi)]}


def paired_c(inj, hosts, g, rng):
    hb = {cid(r): g(r) for r in hosts}
    G = {}
    for r in inj:
        if cid(r) in hb:
            d = g(r) - hb[cid(r)]
            G.setdefault(cid(r), []).append(1.0 if d > 0 else (0.5 if d == 0 else 0.0))
    allv = [x for v in G.values() for x in v]
    if not allv:
        return None
    lo, hi = cluster_boot(G, lambda pick: float(np.mean([x for p in pick for x in p])), rng)
    k = int(sum(x == 1.0 for x in allv))
    nt = int(sum(x != 0.5 for x in allv))
    return {"value": float(np.mean(allv)), "ci": [float(lo), float(hi)], "n_pairs": len(allv), "n_hosts": len(G),
            "wins": k, "ties": len(allv) - nt, "binom_p": float(binomtest(k, nt, 0.5).pvalue) if nt else None}


def nn_c(pos, neg, g, rng, k=5):
    P = np.array([[r["host_mag"], r["host_colour"]] for r in pos], float)
    N = np.array([[r["host_mag"], r["host_colour"]] for r in neg], float)
    s = np.nanstd(np.vstack([P, N]), 0) + 1e-9
    gp, gn = np.array([g(r) for r in pos]), np.array([g(r) for r in neg])
    NN = [np.argsort(np.hypot(*((N - P[i]) / s).T))[:k] for i in range(len(P))]
    C = [(gp[i] > gn[NN[i]]) + 0.5 * (gp[i] == gn[NN[i]]) for i in range(len(P))]
    pc = {}
    for i, r in enumerate(pos):
        pc.setdefault(cid(r), []).append(i)
    pkeys = list(pc)
    est = float(np.mean([c.mean() for c in C]))
    vals = []
    for _ in range(NB):
        w = np.bincount(rng.integers(0, len(neg), len(neg)), minlength=len(neg)).astype(float)
        per = []
        for j in rng.integers(0, len(pkeys), len(pkeys)):
            for i in pc[pkeys[j]]:
                ww = w[NN[i]]
                if ww.sum() > 0:
                    per.append(float((C[i] * ww).sum() / ww.sum()))
        vals.append(np.mean(per))
    return {"auc": est, "ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "k": k}


def lda_scorer(path):
    m = json.loads(Path(path).read_text())
    mu, sd, w = np.array(m["mu"]), np.array(m["sd"]), np.array(m["w"])
    return lambda r: float(((np.log(np.array([r["feat"]["S7"][k] for k in m["keys"]]) + 1e-3) - mu) / sd) @ w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-ho", required=True)
    ap.add_argument("--dev-feat", required=True)
    ap.add_argument("--lda", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = [json.loads(l) for l in Path(a.feat_ho).read_text().splitlines()]
    D = [json.loads(l) for l in Path(a.dev_feat).read_text().splitlines()]
    devnull = {(r["cell"], r["label"]) for r in D if r["type"] in DEV_NULL_T and r.get("label") is not None}
    isdev = lambda r: (r["cell"], r.get("label")) in devnull
    by = lambda *t: [r for r in R if r["type"] in t]
    PB, HOSTS, A = by("ho_inj"), by("ho_host"), by("v2_inj")
    NULLS = by("m_null", "v2_null_m")
    rng = np.random.default_rng(SEED)
    S7 = lda_scorer(a.lda)
    G = {"S2": lambda r: E.val(r, "S2", "s2_tang_frac"), "S4": lambda r: E.val(r, "S4", "s4_h0_tang"),
         "S5": lambda r: E.val(r, "S5", "s5_multi"), "S7": S7, "v1": lambda r: float(r.get("v1") or 0)}
    dev_hosts = {cid(r) for r in HOSTS if isdev(r)}
    sub = lambda rs: [r for r in rs if cid(r) not in dev_hosts]
    PBd, HOSTSd = sub(PB), sub(HOSTS)
    Nd = [r for r in NULLS if not isdev(r)]
    out = {"overlap": {"held_out_nulls": len(NULLS), "held_out_nulls_that_were_dev_nulls": sum(isdev(r) for r in NULLS),
                       "of_which_v2_null_m": sum(isdev(r) for r in by("v2_null_m")),
                       "of_which_m_null": sum(isdev(r) for r in by("m_null")),
                       "setB_hosts": len(HOSTS), "setB_hosts_that_were_dev_nulls": len(dev_hosts),
                       "setA_hosts_equal_v2_null_m_hosts": sorted({cid(r) for r in A}) == sorted({cid(r) for r in by("v2_null_m")}),
                       "setA_hosts_that_were_dev_nulls": len({cid(r) for r in A if isdev(r)})},
           "n_disjoint": {"setB_inj": len(PBd), "setB_hosts": len(HOSTSd), "nulls": len(Nd), "setA_inj": len(A)},
           "rows": {}, "rows_full_cluster": {}}
    arts = {t: sub(by(t)) for t in ("art_zero", "art_lowsn", "art_psfown")}
    out["n_disjoint"]["artefact_hosts"] = len({cid(r) for r in arts["art_lowsn"]})
    for nm, g in G.items():
        row = {"B_vs_nulls": auc_c(PBd, Nd, g, rng), "B_nn_matched": nn_c(PBd, Nd, g, rng),
               "B_vs_own_hosts_unpaired": auc_c(PBd, HOSTSd, g, rng), "paired_B": paired_c(PBd, HOSTSd, g, rng),
               "host_draw_offset": auc_c(HOSTSd, Nd, g, rng), "A_vs_nulls": auc_c(A, Nd, g, rng), "by_te": {}, "artefacts": {}}
        for lo, hi in TE_BINS:
            pp = [r for r in PBd if lo <= r["theta_e"] < hi]
            row["by_te"]["%.1f-%.1f" % (lo, hi)] = auc_c(pp, Nd, g, rng) if len(pp) >= 5 else {"n_pos": len(pp)}
        for t, rs in arts.items():
            row["artefacts"][t] = paired_c(rs, HOSTSd, g, rng)
        out["rows"][nm] = row
        out["rows_full_cluster"][nm] = {"B_vs_matched120": auc_c(PB, NULLS, g, rng), "A_vs_matched120": auc_c(A, NULLS, g, rng),
                                        "paired_B_40": paired_c(PB, HOSTS, g, rng)}
    v2 = lambda r: float(r["v2"])
    Nd2 = [r for r in Nd if r.get("v2") is not None]
    out["v2_A_vs_nulls"] = auc_c(A, Nd2, v2, rng)
    out["n_disjoint"]["nulls_with_v2"] = len(Nd2)
    # H1: pairwise differences with S7
    out["diffs_S7"] = {}
    for o in ("S2", "S4", "S5"):
        out["diffs_S7"]["S7-" + o] = {"B_vs_nulls": diff_c(PBd, Nd, G["S7"], G[o], rng),
                                      "B_vs_own_hosts": diff_c(PBd, HOSTSd, G["S7"], G[o], rng),
                                      "A_vs_nulls": diff_c(A, Nd, G["S7"], G[o], rng)}
    # stacks
    REF = NULLS
    G["v2"] = v2

    def ecdf(f):
        ref = np.sort([G[f](r) for r in REF if f != "v2" or r.get("v2") is not None])
        return lambda x: float(np.searchsorted(ref, x, side="right") / len(ref))
    EC = {f: ecdf(f) for f in ("S2", "S4", "S7", "v2")}
    stk = lambda fs: (lambda r: sum(EC[f](G[f](r)) for f in fs))
    stacks = {"S2+S4": ["S2", "S4"], "S2+S4+S7": ["S2", "S4", "S7"], "v2+S2+S4": ["v2", "S2", "S4"],
              "v2+S2+S4+S7": ["v2", "S2", "S4", "S7"], "v2 alone": ["v2"]}
    real = [r for r in D if r["type"] == "known"] + by("known")
    for r in real:
        if r.get("v2") is None and "wide_ownpsf" in r["key"]:
            r["v2"] = L013749_V2_WIDE
    out["stacks"] = {}
    for nm, fs in stacks.items():
        g = stk(fs)
        o = {}
        if "v2" not in fs:
            o["set_B"] = auc_c(PBd, Nd, g, rng)
            o["set_A"] = auc_c(A, Nd, g, rng)
            nref = Nd
        else:
            o["set_A"] = auc_c(A, Nd2, g, rng)
            nref = Nd2
        o["real_null_frac"] = {r["key"]: (float(np.mean([g(x) >= g(r) for x in nref]))
                                          if all(f != "v2" or r.get("v2") is not None for f in fs) else None) for r in real}
        o["n_null_ref"] = len(nref)
        out["stacks"][nm] = o
    out["stack_diffs"] = {"B: (S2+S4+S7) - S7": diff_c(PBd, Nd, stk(["S2", "S4", "S7"]), G["S7"], rng),
                          "B: (S2+S4) - S2": diff_c(PBd, Nd, stk(["S2", "S4"]), G["S2"], rng),
                          "B: (S2+S4+S7) - (S2+S4)": diff_c(PBd, Nd, stk(["S2", "S4", "S7"]), stk(["S2", "S4"]), rng),
                          "A: (v2+S2+S4) - (S2+S4)": diff_c(A, Nd2, stk(["v2", "S2", "S4"]), stk(["S2", "S4"]), rng),
                          "A: (S2+S4+S7) - (S2+S4)": diff_c(A, Nd, stk(["S2", "S4", "S7"]), stk(["S2", "S4"]), rng)}
    out["real_single"] = {nm: {r["key"]: float(np.mean([G[nm](x) >= G[nm](r) for x in Nd])) for r in real}
                          for nm in ("S2", "S4", "S5", "S7")}
    out["real_lens_note"] = "L003345 and L012487 are in cell 63y64, a training cell of the S7 LDA: their S7 ranks are not held out."
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    f = lambda d: "%.3f [%.3f, %.3f]" % (d["auc"], d["ci"][0], d["ci"][1]) if d and d.get("auc") is not None else "-"
    fp = lambda d: "%.3f [%.3f, %.3f] (%d/%d, p=%.2f)" % (d["value"], d["ci"][0], d["ci"][1], d["wins"], d["n_pairs"], d["binom_p"] if d["binom_p"] is not None else 1.0) if d else "-"
    fd = lambda d: "%+.3f [%+.3f, %+.3f]" % (d["diff"], d["ci"][0], d["ci"][1])
    print(json.dumps({"overlap": out["overlap"], "n_disjoint": out["n_disjoint"]}))
    for nm, r in out["rows"].items():
        print(nm, "| B", f(r["B_vs_nulls"]), "| NN", f(r["B_nn_matched"]), "| own-hosts", f(r["B_vs_own_hosts_unpaired"]),
              "| paired", fp(r["paired_B"]), "| offset", f(r["host_draw_offset"]), "| A", f(r["A_vs_nulls"]))
        print("   te:", " / ".join("%s n=%d %s" % (k, v["n_pos"], f(v) if "auc" in v else "-") for k, v in r["by_te"].items()))
        print("   art:", {k: fp(v) for k, v in r["artefacts"].items()})
        fc = out["rows_full_cluster"][nm]
        print("   full set cluster CI: B", f(fc["B_vs_matched120"]), "A", f(fc["A_vs_matched120"]), "paired", fp(fc["paired_B_40"]))
    print("v2 A vs disjoint nulls", f(out["v2_A_vs_nulls"]))
    for k, v in out["diffs_S7"].items():
        print(k, {kk: fd(vv) for kk, vv in v.items()})
    for k, v in out["stacks"].items():
        print(k, {kk: (f(vv) if isinstance(vv, dict) and "auc" in vv else vv) for kk, vv in v.items()})
    for k, v in out["stack_diffs"].items():
        print(k, fd(v))
    print("real single", json.dumps(out["real_single"]))


if __name__ == "__main__":
    main()
