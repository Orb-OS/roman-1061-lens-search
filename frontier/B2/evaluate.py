"""Evaluation (held-out cells): compose every evaluation mock from the cached baselines and the injection results,
apply the FROZEN estimator once, and compute T1-T4 against the predeclared bars. Then (separate command) the real
field. usage: python -I evaluate.py tests | real
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2core as B       # noqa: E402
import estimator as E    # noqa: E402
import mocks as MK       # noqa: E402
import numpy as np       # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def frozen():
    fr = json.loads((B.HERE / "FREEZE.json").read_text())
    mp = B.HERE / "frozen_model.json"
    h = hashlib.sha256(mp.read_bytes()).hexdigest()
    assert h == fr["sha256"]["frozen_model.json"], "frozen model changed since the freeze"
    for f, hh in fr["sha256"].items():
        if f.endswith(".py"):
            assert hashlib.sha256((B.HERE / f).read_bytes()).hexdigest() == hh, "%s changed since the freeze" % f
    return E.model_from_json(json.loads(mp.read_text())["model"]), fr


def tests():
    model, fr = frozen()
    bases = {c: MK.load_base(c) for c in B.EVAL_CELLS}
    pool = MK.eval_pool(bases)
    specs = MK.eval_mock_specs(pool)
    res = {}
    for c in B.EVAL_CELLS:
        res.update(MK.read_results(B.WORK / ("eval_%s.jsonl" % c)))
    pmag = np.array([p[2] for p in pool])
    pA, pR = E.features([bases[c]["segs"][i] for c, i, _ in pool])
    rows = []
    n_bad = 0
    t0 = time.time()
    for sp in specs:
        sl = sp["slots"]
        mag, A, R = pmag[sl].copy(), pA[sl].copy(), pR[sl].copy()
        tes = []
        for s, (te, _) in sp["lens"].items():
            r = res["ev_%d_%d_%d" % (sp["ri"], sp["j"], s)]
            if r["status"] != 0:
                n_bad += 1
            A[s], R[s] = E.host_feature(r["segs"])
            tes.append(te)
        e = E.estimate(model, E.counts(mag, A, R))
        N = sp["N"]
        rows.append({"rate": sp["rate"], "j": sp["j"], "N": N, "mu": sp["mu"], "te_mean_true": B.te_mean(sp["mu"]),
                     "te_mean_sample": float(np.mean(tes)) if tes else None, **e,
                     "cov68": bool(e["lo68"] <= N <= e["hi68"]), "cov95": bool(e["lo95"] <= N <= e["hi95"]),
                     "pull": float((e["N_hat"] - N) / max(e["sigma"], 1e-9)),
                     "te_cov68": bool(e["mu_lo68"] <= sp["mu"] <= e["mu_hi68"])})
    pos = [r for r in rows if r["rate"] > 0]
    nul = [r for r in rows if r["rate"] == 0]
    k1 = sum(r["cov68"] for r in pos)
    out = {"M": len(pool), "n_mocks": len(rows), "injections_status_nonzero": n_bad, "seconds": time.time() - t0,
           "s_sys": fr["s_sys_chosen"]}
    pulls = [r["pull"] for r in pos]
    out["T1"] = {"cov68": k1 / len(pos), "n": len(pos), "k": k1, "wilson95": wilson(k1, len(pos)),
                 "median_pull": float(np.median(pulls)),
                 "pass_cov": bool(0.60 <= k1 / len(pos) <= 0.76), "pass_pull": bool(abs(np.median(pulls)) <= 0.5)}
    out["T1"]["pass"] = out["T1"]["pass_cov"] and out["T1"]["pass_pull"]
    out["T1"]["per_rate"] = {str(r): {"cov68": float(np.mean([x["cov68"] for x in pos if x["rate"] == r])),
                                      "median_pull": float(np.median([x["pull"] for x in pos if x["rate"] == r])),
                                      "median_N_hat": float(np.median([x["N_hat"] for x in pos if x["rate"] == r])),
                                      "N_true": int(round(r * len(pool))),
                                      "median_sigma": float(np.median([x["sigma"] for x in pos if x["rate"] == r]))}
                             for r in MK.RATES if r > 0}
    k2 = sum(r["excl0_95"] for r in nul)
    out["T2"] = {"excl0_rate": k2 / len(nul), "k": k2, "n": len(nul), "wilson95": wilson(k2, len(nul)),
                 "median_N_hat": float(np.median([r["N_hat"] for r in nul])),
                 "median_hi95": float(np.median([r["hi95"] for r in nul])), "pass": bool(k2 / len(nul) <= 0.10)}
    out["T3"] = {}
    for r in (0.005, 0.01, 0.02):
        sel = [x for x in rows if x["rate"] == r]
        k = sum(x["excl0_95"] for x in sel)
        out["T3"][str(r)] = {"power": k / len(sel), "k": k, "n": len(sel), "wilson95": wilson(k, len(sel))}
    out["T3"]["pass"] = bool(out["T3"]["0.02"]["power"] >= 0.5)
    sel = [x for x in rows if x["rate"] >= 0.02]
    k4 = sum(x["te_cov68"] for x in sel)
    out["T4"] = {"te_cov68": k4 / len(sel), "k": k4, "n": len(sel), "wilson95": wilson(k4, len(sel)),
                 "median_te_interval_width": float(np.median([x["te_mean_hi68"] - x["te_mean_lo68"] for x in sel]))}
    out["outcome"] = "PASS" if (out["T1"]["pass"] and out["T2"]["pass"] and out["T3"]["pass"]) else "MEASURED NEGATIVE"
    out["failed"] = [t for t in ("T1", "T2", "T3") if not out[t]["pass"]]
    out["peak_rss_mb"] = B.peak_rss_mb()
    (B.WORK / "eval_mocks.json").write_text(json.dumps(rows))
    (B.HERE / "eval_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def real():
    model, fr = frozen()
    assert (B.HERE / "eval_results.json").exists(), "T1-T3 must run before the real field"
    out = {"note": "UNVERIFIED prototype output; training cells are in-sample for q0 and q1", "fields": {}}

    def field(cells, excl_known=True):
        mag, A, R = [], [], []
        for c in cells:
            b = MK.load_base(c)
            m = MK.pool_mask(b) if excl_known else (b["status"] == 0)
            a_, r_ = E.features([b["segs"][i] for i in np.nonzero(m)[0]])
            mag.append(b["mag"][m]); A.append(a_); R.append(r_)
        e = E.estimate(model, E.counts(np.concatenate(mag), np.concatenate(A), np.concatenate(R)))
        e["upper95"] = e["hi95"]
        e["rate_hat"] = e["N_hat"] / e["M"]
        e["rate_upper95"] = e["hi95"] / e["M"]
        return e
    out["fields"]["all7_pool"] = field(B.ALL_CELLS)
    out["fields"]["all7_incl_known"] = field(B.ALL_CELLS, excl_known=False)
    out["fields"]["eval4_pool"] = field(B.EVAL_CELLS)
    out["fields"]["eval4_incl_known"] = field(B.EVAL_CELLS, excl_known=False)
    for c in B.ALL_CELLS:
        out["fields"][c] = field([c], excl_known=False)
    (B.HERE / "real_field.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    B.set_low_priority()
    {"tests": tests, "real": real}[sys.argv[1]]()
