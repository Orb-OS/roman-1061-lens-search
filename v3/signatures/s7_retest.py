"""S7 host-leakage re-test and S2/S4/S7 stacks (lead, instructed by Ops, 12 Dec 2026). See results/S7_RETEST.md.

SUPERSEDED IN PART by the review of d962b390 (M1, M2, M3): the null pool, pass rule and bootstrap below are the
first draft. The reported analysis is --stage eval2, whose design and pass rule are stated in results/S7_RETEST.md
section 1. --stage eval is kept only as the featurisation step that writes rows.jsonl.

  python s7_retest.py --stage eval2 --S S --out S/sigwork/s7rt --res results

FIRST-DRAFT PRE-STATEMENT (written before any score from this script was seen)
  S7r  = the FROZEN S7 classifier (results/s7_lda_frozen.json: same keys, mu, sd, w; nothing refitted) reading the
         galaxy-subtracted residual ONLY. The ONE change: sigs.Prep normally divides the band-passed residual by
         the per-pixel sigma sqrt((s err)^2 + (0.03 host)^2), which carries the host's light profile (pipeline err
         includes host Poisson noise; the 0.03 x host term is the host model itself). S7r replaces that sigma by a
         constant inside the valid mask, so the map S7 reads is DoG(residual) / (robust annulus scatter) and holds no
         host-profile term. Everything else (DoG, masks, annulus, polar unwrap, filters) is unchanged.
  morphology: one single-Sersic fit (n, q -> ellipticity 1-q, r_e, PA, amplitude; centre fixed at the v2 stage-1
         centre) to the stack HOST MODEL image of each stamp (v2's stage-1 double Sersic, PSF-convolved, 3.4" box),
         least squares on log intensity over pixels with R <= 2.5" and model > 0. Identical procedure for injection
         hosts (their uninjected stamps) and nulls.
  null pool: every non-lens host with a stamp in the held-out cells 61y59, 61y61, 62y57, 63y58: the held-out rerun's
         matched nulls (m_null, v2_null_m), the development held-out nulls (null_matched, null_all, null_extra;
         deduplicated by cell + label) and up to N_EXTRA further hosts per cell from the v2 matched-host pool not used
         elsewhere (stamped here). Core colour computed with inject_v2.core_colour for every pool host.
  matching: standardised (F146 kron mag, core colour, Sersic n [log], ellipticity); for each of the 40 set-B hosts
         its K = 5 nearest pool nulls; the matched null set is the union. Balance reported per variable (KS p).
  report: set-B AUC vs matched nulls (S7 and S7r); host-only leak AUC (uninjected set-B hosts vs matched nulls);
         paired P(score(art_lowsn) > score(same host)) and paired for art_zero; 95% CIs from 1000 bootstrap
         resamples. PASS (per S7 version) iff leak CI contains 0.5 AND low-S/N paired <= 0.55 AND zero-flux paired
         == 0.50. Until S7 passes it stays out of every claim.
  stacks: score = sum over features of ECDF_nulls(x) (the fraction of the reference nulls at or below x; reference =
         the 120 held-out-rerun matched nulls, which all carry v2 scores). No weights, nothing fitted. Stacks
         S2+S4, S2+S4+S7, S2+S4+S7r, and on set A also v2+S2+S4, v2+S2+S4+S7, v2+S2+S4+S7r. Real-lens null
         fractions = fraction of the reference nulls whose stack score >= the lens's.

  python s7_retest.py --stage cells --S S --out S/sigwork/s7rt     (one cell at a time; stamps + colours)
  python s7_retest.py --stage eval  --S S --out S/sigwork/s7rt --res results
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.stats import ks_2samp

import eval_sigs as E
import sigs

HELD = ["054m53x61y59", "054m53x61y61", "054m53x62y57", "054m53x63y58"]
N_EXTRA, K = 30, 5
NB = 1000
SEED = 20261212


# ============================================================================ residual-only S7
def prep_resid_only(st, meta):
    st2 = dict(st)
    v = st["valid"].astype(bool)
    st2["err"] = np.where(v[None], 1.0, np.inf).astype(np.float32) * np.ones_like(st["err"])
    return sigs.Prep(st2, meta)


def lda(path):
    m = json.loads(Path(path).read_text())
    mu, sd, w = np.array(m["mu"]), np.array(m["sd"]), np.array(m["w"])
    return lambda f: float(((np.log(np.array([f[k] for k in m["keys"]]) + 1e-3) - mu) / sd) @ w)


# ============================================================================ morphology
def sersic_fit(host, xc, yc):
    n0 = host.shape[0]
    yy, xx = np.mgrid[0:n0, 0:n0]
    dx, dy = (xx - xc) * sigs.PIX, (yy - yc) * sigs.PIX
    m = (np.hypot(dx, dy) <= 2.5) & (host > 0) & np.isfinite(host)
    if m.sum() < 30:
        return None
    X, Y, L = dx[m], dy[m], np.log(host[m])

    def model(p):
        n, q, phi, lre, la = p
        c, s = np.cos(phi), np.sin(phi)
        xp, yp = c * X + s * Y, -s * X + c * Y
        r = np.sqrt(q * xp * xp + yp * yp / q) + 1e-4
        bn = 2 * n - 1 / 3 + 4 / (405 * n)
        return la - bn * ((r / np.exp(lre)) ** (1 / n) - 1)
    best = None
    for n0_ in (1.0, 2.5, 4.0):
        for phi0 in (0.0, np.pi / 2):
            p0 = [n0_, 0.7, phi0, np.log(0.5), float(np.median(L))]
            try:
                r = least_squares(lambda p: model(p) - L, p0, bounds=([0.3, 0.1, -np.pi, np.log(0.02), -50],
                                                                    [8.0, 1.0, 2 * np.pi, np.log(10), 50]), max_nfev=300)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
    n, q, phi, lre, _ = best.x
    return {"sersic_n": float(n), "ell": float(1 - q), "re_as": float(np.exp(lre)), "rms_log": float(np.sqrt(2 * best.cost / m.sum()))}


# ============================================================================ stage: cells
def stage_cells(a):
    import stamps as ST
    V, IJ = ST.V, ST.IJ
    S = Path(a.S)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ci, cell in enumerate(HELD):
        f = out / ("%s.json" % cell)
        if f.exists():
            continue
        t0 = time.time()
        ctx = V.CellContext(str(S / "data"), cell, cache_dir=str(S / "v2work"))
        lab2i = {int(l): j for j, l in enumerate(ctx.cat["label"])}
        used = set()
        for d in (S / "sigwork/stamps", S / "sigwork/stamps_ho"):
            p = d / ("%s.json" % cell)
            if p.exists():
                used |= {int(m["label"]) for m in json.loads(p.read_text()) if m.get("label") is not None}
        pool, _ = IJ.matched_hosts(ctx)
        rest = [int(i) for i in pool if int(ctx.cat["label"][i]) not in used]
        rng = np.random.default_rng(SEED + ci)
        pick = [rest[j] for j in rng.permutation(len(rest))[:N_EXTRA]]
        arrs = {"res": [], "err": [], "host": [], "valid": [], "ext": []}
        metas = []
        for i in pick:
            x, y = float(ctx.cat["x_centroid"][i]), float(ctx.cat["y_centroid"][i])
            st, meta = ST.residual_stamp(ctx, x, y)
            if st is None:
                continue
            for k in arrs:
                arrs[k].append(st[k])
            metas.append(dict(meta, key="mnull2:%d" % ctx.cat["label"][i], type="m_null2", cell=cell,
                              label=int(ctx.cat["label"][i]), mag_f146=float(ctx.cat["kron_abmag"][i]),
                              colour=float(IJ.core_colour(ctx, i))))
        colours = {}
        for lab in used | {m["label"] for m in metas}:
            if lab in lab2i:
                i = lab2i[lab]
                colours[str(lab)] = {"colour": float(IJ.core_colour(ctx, i)), "mag_f146": float(ctx.cat["kron_abmag"][i])}
        if metas:
            np.savez(out / ("%s.npz" % cell), **{k: np.array(v) for k, v in arrs.items()})
        f.write_text(json.dumps({"stamped": metas, "colours": colours, "pool_remaining": len(rest),
                                 "seconds": time.time() - t0}, default=float))
        print(cell, "pool remaining", len(rest), "stamped", len(metas), "%.0f s" % (time.time() - t0), flush=True)
        del ctx


# ============================================================================ stage: eval
def load_dir(d, cells=None, only_types=None, extra_meta=None):
    out = []
    for f in sorted(Path(d).glob("*.json")):
        z = f.with_suffix(".npz")
        if not z.exists():
            continue
        j = json.loads(f.read_text())
        metas = j["stamped"] if isinstance(j, dict) else j
        if cells and metas and metas[0]["cell"] not in cells and not any(m["type"] == "known" for m in metas):
            continue
        arr = np.load(z)
        arr = {k: arr[k] for k in arr.files}
        for i, m in enumerate(metas):
            if only_types and m["type"] not in only_types:
                continue
            out.append((m, {k: v[i] for k, v in arr.items()}))
    return out


def ci_auc(pos, neg, rng):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    b = [E.auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(NB)]
    return {"auc": E.auc(pos, neg), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "n_pos": int(len(pos)), "n_null": int(len(neg))}


def paired(a_, hosts):
    hb = {(r["cell"], r["label"]): r for r in hosts}
    return lambda g: (lambda d: float(((d > 0) + 0.5 * (d == 0)).mean()) if d.size else None)(
        np.array([g(r) - g(hb[(r["cell"], r["label"])]) for r in a_ if (r["cell"], r["label"]) in hb]))


def stage_eval(a):
    S = Path(a.S)
    res = Path(a.res)
    score_s7 = lda(res / "s7_lda_frozen.json")
    rng = np.random.default_rng(1)
    rows = []          # dicts: key, cell, label, type, theta, v2, S2, S4, S7, S7r, mag, colour, n, ell

    def featurise(m, st, kind):
        p = sigs.Prep(st, m)
        pr = prep_resid_only(st, m)
        mo = sersic_fit(st["host"], m["xc"], m["yc"]) or {}
        return {"key": m["key"], "cell": m["cell"], "label": m.get("label"), "type": kind, "v2": m.get("v2_score"),
                "theta": (m.get("truth") or {}).get("theta_e", m.get("theta_e_v2")),
                "S2": sigs.s2(p)["s2_tang_frac"], "S4": sigs.s4(p)["s4_h0_tang"], "S7": score_s7(sigs.s7(p)),
                "S7r": score_s7(sigs.s7(pr)), "mag": m.get("mag_f146"), "colour": m.get("colour"),
                "n": mo.get("sersic_n"), "ell": mo.get("ell"), "morph_rms": mo.get("rms_log")}
    colours = {}
    for cell in HELD:
        j = json.loads((Path(a.out) / ("%s.json" % cell)).read_text())
        colours[cell] = j["colours"]
        print(cell, "pool remaining", j["pool_remaining"], "stamped", len(j["stamped"]), flush=True)
    feat_cache = Path(a.out) / "rows.jsonl"
    done = {}
    if feat_cache.exists():
        for l in feat_cache.read_text().splitlines():
            r = json.loads(l)
            done[(r["cell"], r["key"])] = r
    fh = open(feat_cache, "a")
    t0 = time.time()
    n_done = 0
    srcs = [(S / "sigwork/stamps_ho", None), (Path(a.out), None), (S / "sigwork/stamps", set(HELD))]
    for d, cells in srcs:
        for m, st in load_dir(d, cells):
            t = m["type"]
            if d.name == "stamps" and not (t == "known" or (t in ("null_matched", "null_all", "null_extra") and m["cell"] in HELD)):
                continue
            if t == "art_psfown":
                continue
            if (m["cell"], m["key"]) in done:
                continue
            if m.get("colour") is None and m["cell"] in colours and str(m.get("label")) in colours[m["cell"]]:
                m["colour"] = colours[m["cell"]][str(m["label"])]["colour"]
                m["mag_f146"] = m.get("mag_f146") or colours[m["cell"]][str(m["label"])]["mag_f146"]
            r = featurise(m, st, t)
            r["src"] = d.name
            done[(m["cell"], m["key"])] = r
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            n_done += 1
    fh.close()
    print("featurised %d new rows in %.0f s" % (n_done, time.time() - t0), flush=True)
    R = list(done.values())
    by = lambda *ts: [r for r in R if r["type"] in ts]
    PB, HOSTS, A = by("ho_inj"), by("ho_host"), by("v2_inj")
    REF = by("m_null", "v2_null_m")                       # the 120 held-out-rerun matched nulls (all with v2)
    # null pool for morphology matching, deduplicated by cell + label (prefer the held-out-rerun record)
    pool = {}
    for r in by("m_null", "v2_null_m", "m_null2") + [x for x in by("null_matched", "null_all", "null_extra") if x["src"] == "stamps"]:
        k = (r["cell"], r["label"])
        if k not in pool and None not in (r["mag"], r["colour"], r["n"], r["ell"]):
            pool[k] = r
    pool = list(pool.values())
    host_keys = {(r["cell"], r["label"]) for r in HOSTS}
    pool = [r for r in pool if (r["cell"], r["label"]) not in host_keys]
    Z = lambda r: [r["mag"], r["colour"], np.log(r["n"]), r["ell"]]
    P = np.array([Z(r) for r in HOSTS], float)
    N = np.array([Z(r) for r in pool], float)
    sd = np.std(np.vstack([P, N]), 0) + 1e-9
    sel = set()
    for i in range(len(P)):
        d = np.sqrt((((N - P[i]) / sd) ** 2).sum(1))
        sel |= set(np.argsort(d)[:K].tolist())
    MN = [pool[i] for i in sorted(sel)]
    names = ["F146 mag", "core colour", "log Sersic n", "ellipticity"]
    bal = {nm: {"hosts_median": float(np.median(P[:, j])), "matched_median": float(np.median(np.array([Z(r) for r in MN])[:, j])),
                "pool_median": float(np.median(N[:, j])),
                "ks_p_matched": float(ks_2samp(P[:, j], np.array([Z(r) for r in MN])[:, j]).pvalue),
                "ks_p_pool": float(ks_2samp(P[:, j], N[:, j]).pvalue)} for j, nm in enumerate(names)}
    out = {"n": {"set_B": len(PB), "hosts": len(HOSTS), "pool": len(pool), "matched_nulls": len(MN), "K": K,
                 "pool_by_type": {t: sum(r["type"] == t for r in pool) for t in sorted({r["type"] for r in pool})}},
           "balance": bal, "s7": {}}
    pr = paired(by("art_lowsn"), HOSTS)
    pz = paired(by("art_zero"), HOSTS)
    for v in ("S7", "S7r"):
        g = lambda r, v=v: r[v]
        leak = ci_auc([g(r) for r in HOSTS], [g(r) for r in MN], rng)
        o = {"setB_vs_morph_matched": ci_auc([g(r) for r in PB], [g(r) for r in MN], rng),
             "leak_hosts_vs_morph_matched": leak,
             "setB_vs_ref120": ci_auc([g(r) for r in PB], [g(r) for r in REF], rng),
             "leak_vs_ref120": ci_auc([g(r) for r in HOSTS], [g(r) for r in REF], rng),
             "paired_lowsn": pr(g), "paired_zero": pz(g), "paired_setB": paired(PB, HOSTS)(g)}
        o["pass"] = {"leak_ci_contains_0.5": bool(leak["ci"][0] <= 0.5 <= leak["ci"][1]),
                     "lowsn_paired_le_0.55": bool(o["paired_lowsn"] is not None and o["paired_lowsn"] <= 0.55),
                     "zero_paired_eq_0.50": bool(o["paired_zero"] is not None and abs(o["paired_zero"] - 0.5) < 1e-9)}
        o["PASS"] = all(o["pass"].values())
        out["s7"][v] = o
    for v in ("S2", "S4"):
        g = lambda r, v=v: r[v]
        out["s7"][v + " (reference)"] = {"setB_vs_morph_matched": ci_auc([g(r) for r in PB], [g(r) for r in MN], rng),
                                         "leak_hosts_vs_morph_matched": ci_auc([g(r) for r in HOSTS], [g(r) for r in MN], rng),
                                         "paired_lowsn": pr(g), "paired_zero": pz(g)}
    # ---------------- stacks: sum of null-ECDFs over the 120 reference nulls
    def ecdf(feat):
        ref = np.sort([r[feat] for r in REF if r[feat] is not None])
        return lambda x: float(np.searchsorted(ref, x, side="right") / len(ref))
    E_ = {f: ecdf(f) for f in ("S2", "S4", "S7", "S7r", "v2")}
    stacks = {"S2+S4": ["S2", "S4"], "S2+S4+S7": ["S2", "S4", "S7"], "S2+S4+S7r": ["S2", "S4", "S7r"],
              "v2+S2+S4": ["v2", "S2", "S4"], "v2+S2+S4+S7": ["v2", "S2", "S4", "S7"], "v2+S2+S4+S7r": ["v2", "S2", "S4", "S7r"],
              "v2 alone": ["v2"]}
    st_ = lambda r, fs: sum(E_[f](r[f]) for f in fs)
    real = by("known")
    v2_real = {"EUCL-DR1-L013749:wide_ownpsf": 26580.628965304157}   # v2work/L013749_wide_ownpsf.jsonl (own-PSF v2 run)
    for r in real:
        if r["v2"] is None and r["key"] in v2_real:
            r["v2"] = v2_real[r["key"]]
    out["stacks"] = {}
    for nm, fs in stacks.items():
        refs = np.array([st_(r, fs) for r in REF])
        o = {}
        if "v2" not in fs:
            o["set_B"] = ci_auc([st_(r, fs) for r in PB], refs, rng)
        o["set_A"] = ci_auc([st_(r, fs) for r in A], refs, rng)
        o["real_null_frac"] = {r["key"]: (float((refs >= st_(r, fs)).mean()) if all(r[f] is not None for f in fs) else None)
                               for r in real}
        out["stacks"][nm] = o
    out["morph_fit_rms_log_median"] = float(np.median([r["morph_rms"] for r in R if r["morph_rms"] is not None]))
    res.mkdir(exist_ok=True)
    (res / "s7_retest_summary.json").write_text(json.dumps(out, indent=1, default=float))
    f = lambda d: "%.3f [%.3f, %.3f]" % (d["auc"], d["ci"][0], d["ci"][1])
    print(json.dumps(out["n"]))
    for k, v in bal.items():
        print("balance", k, v)
    for v, o in out["s7"].items():
        print(v, {k: (f(x) if isinstance(x, dict) and "auc" in x else x) for k, x in o.items()})
    for nm, o in out["stacks"].items():
        print(nm, {k: (f(x) if isinstance(x, dict) and "auc" in x else x) for k, x in o.items()})


# ============================================================================ stage: eval2 (design of results/S7_RETEST.md section 1)
def stage_eval2(a):
    """Post-review design (M1, M2, M3). Reads the featurisation cache rows.jsonl written by --stage eval; the eval
    stage's own analysis is superseded and not reported."""
    import disjoint_eval as DE
    S, res = Path(a.S), Path(a.res)
    R = [json.loads(l) for l in (Path(a.out) / "rows.jsonl").read_text().splitlines()]
    ho = {(r["cell"], r["key"]): r for r in map(json.loads, (S / "sigwork/features_ho.jsonl").read_text().splitlines())}
    D = [json.loads(l) for l in (S / "sigwork/features.jsonl").read_text().splitlines()]
    devnull = {(r["cell"], r["label"]) for r in D if r["type"] in DE.DEV_NULL_T and r.get("label") is not None}
    for r in R:
        h = ho.get((r["cell"], r["key"]))
        if h:
            r["v2"] = h.get("v2") if r.get("v2") is None else r["v2"]
            r["mag"] = r["mag"] if r.get("mag") is not None else h.get("host_mag")
            r["colour"] = r["colour"] if r.get("colour") is not None else h.get("host_colour")
            r["theta"] = r["theta"] if r.get("theta") is not None else h.get("theta_e")
    by = lambda *ts: [r for r in R if r["type"] in ts and r.get("src") != "stamps"]
    isdev = lambda r: (r["cell"], r.get("label")) in devnull
    HOSTS_all = by("ho_host")
    dev_hosts = {DE.cid(r) for r in HOSTS_all if isdev(r)}
    sub = lambda rs: [r for r in rs if DE.cid(r) not in dev_hosts]
    PB, HOSTS, A = sub(by("ho_inj")), sub(HOSTS_all), by("v2_inj")
    host_keys = {DE.cid(r) for r in HOSTS_all}
    REF = by("m_null", "v2_null_m")
    pool = {}
    for r in by("m_null", "m_null2"):
        k = DE.cid(r)
        zz = (r.get("mag"), r.get("colour"), r.get("n"), r.get("ell"))
        if isdev(r) or k in host_keys or k in pool or None in zz or not np.all(np.isfinite(np.array(zz, float))):
            continue
        pool[k] = r
    pool = list(pool.values())
    Z = lambda r: [r["mag"], r["colour"], np.log(r["n"]), r["ell"]]
    P = np.array([Z(r) for r in HOSTS], float)
    N = np.array([Z(r) for r in pool], float)
    sd = np.std(np.vstack([P, N]), 0) + 1e-9
    sel = set()
    for i in range(len(P)):
        sel |= set(np.argsort(np.sqrt((((N - P[i]) / sd) ** 2).sum(1)))[:K].tolist())
    MN = [pool[i] for i in sorted(sel)]
    M = np.array([Z(r) for r in MN])
    names = ["F146 mag", "core colour", "log Sersic n", "ellipticity"]
    bal = {nm: {"hosts_median": float(np.median(P[:, j])), "matched_median": float(np.median(M[:, j])),
                "pool_median": float(np.median(N[:, j])), "ks_p_matched": float(ks_2samp(P[:, j], M[:, j]).pvalue),
                "ks_p_pool": float(ks_2samp(P[:, j], N[:, j]).pvalue)} for j, nm in enumerate(names)}
    rng = np.random.default_rng(DE.SEED + 7)
    arts = {t: sub(by(t)) for t in ("art_lowsn", "art_zero")}
    out = {"n": {"setB_inj_disjoint": len(PB), "setB_hosts_disjoint": len(HOSTS), "dev_overlap_hosts_dropped": len(dev_hosts),
                 "pool": len(pool), "pool_by_type": {t: sum(r["type"] == t for r in pool) for t in ("m_null", "m_null2")},
                 "matched_nulls": len(MN), "K": K, "artefact_hosts": len({DE.cid(r) for r in arts["art_lowsn"]})},
           "balance": bal, "features": {}}
    for v in ("S7", "S7r", "S2", "S4"):
        g = lambda r, v=v: r[v]
        o = {"P1_host_only_vs_MN": DE.auc_c(HOSTS, MN, g, rng),
             "P2_delta_MN_minus_own": DE.diff_c(PB, MN, g, g, rng, pos2=PB, neg2=HOSTS),
             "P3_lowsn_paired": DE.paired_c(arts["art_lowsn"], HOSTS, g, rng),
             "P4_zero_paired": DE.paired_c(arts["art_zero"], HOSTS, g, rng),
             "setB_vs_MN": DE.auc_c(PB, MN, g, rng), "setB_vs_own_hosts": DE.auc_c(PB, HOSTS, g, rng),
             "paired_setB": DE.paired_c(PB, HOSTS, g, rng)}
        p = {"P1": o["P1_host_only_vs_MN"]["ci"][0] <= 0.5 <= o["P1_host_only_vs_MN"]["ci"][1],
             "P2": o["P2_delta_MN_minus_own"]["ci"][0] <= 0 <= o["P2_delta_MN_minus_own"]["ci"][1],
             "P3": o["P3_lowsn_paired"] is not None and o["P3_lowsn_paired"]["value"] <= 0.55,
             "P4": o["P4_zero_paired"] is not None and abs(o["P4_zero_paired"]["value"] - 0.5) < 1e-9}
        o["criteria"] = {k: bool(x) for k, x in p.items()}
        o["PASS"] = bool(all(p.values()))
        out["features"][v] = o
    out["S7r_minus_S7_setB_vs_MN"] = DE.diff_c(PB, MN, lambda r: r["S7r"], lambda r: r["S7"], rng)
    # stacks (ECDF over the 120 held-out-rerun matched nulls; scored on disjoint nulls)
    Nd = [r for r in REF if not isdev(r)]
    Nd2 = [r for r in Nd if r.get("v2") is not None]

    def ecdf(f):
        ref = np.sort([r[f] for r in REF if r.get(f) is not None])
        return lambda x: float(np.searchsorted(ref, x, side="right") / len(ref))
    EC = {f: ecdf(f) for f in ("S2", "S4", "S7", "S7r", "v2")}
    stk = lambda fs: (lambda r: sum(EC[f](r[f]) for f in fs))
    stacks = {"S2+S4": ["S2", "S4"], "S2+S4+S7": ["S2", "S4", "S7"], "S2+S4+S7r": ["S2", "S4", "S7r"],
              "v2+S2+S4": ["v2", "S2", "S4"], "v2+S2+S4+S7": ["v2", "S2", "S4", "S7"], "v2+S2+S4+S7r": ["v2", "S2", "S4", "S7r"],
              "v2 alone": ["v2"]}
    real = [r for r in R if r["type"] == "known"]
    for r in real:
        if r.get("v2") is None and "wide_ownpsf" in r["key"]:
            r["v2"] = DE.L013749_V2_WIDE
        if r.get("v2") is None:
            d = [x for x in D if x["type"] == "known" and x["key"] == r["key"]]
            r["v2"] = d[0].get("v2") if d else None
    out["stacks"] = {}
    for nm, fs in stacks.items():
        g = stk(fs)
        nref = Nd2 if "v2" in fs else Nd
        o = {"set_A": DE.auc_c(A, nref, g, rng), "n_null": len(nref)}
        if "v2" not in fs:
            o["set_B"] = DE.auc_c(PB, nref, g, rng)
            o["set_B_vs_MN"] = DE.auc_c(PB, MN, g, rng)
        o["real_null_frac"] = {r["key"]: (float(np.mean([g(x) >= g(r) for x in nref])) if all(r.get(f) is not None for f in fs) else None)
                               for r in real}
        out["stacks"][nm] = o
    single = lambda f: (lambda r: r[f])
    out["stack_diffs"] = {"B: (S2+S4+S7) - S7": DE.diff_c(PB, Nd, stk(["S2", "S4", "S7"]), single("S7"), rng),
                          "B: (S2+S4+S7r) - (S2+S4)": DE.diff_c(PB, Nd, stk(["S2", "S4", "S7r"]), stk(["S2", "S4"]), rng),
                          "B: (S2+S4+S7) - (S2+S4)": DE.diff_c(PB, Nd, stk(["S2", "S4", "S7"]), stk(["S2", "S4"]), rng),
                          "A: (v2+S2+S4) - (S2+S4)": DE.diff_c(A, Nd2, stk(["v2", "S2", "S4"]), stk(["S2", "S4"]), rng),
                          "A: (v2+S2+S4+S7) - (v2+S2+S4)": DE.diff_c(A, Nd2, stk(["v2", "S2", "S4", "S7"]), stk(["v2", "S2", "S4"]), rng)}
    out["real_single"] = {f: {r["key"]: float(np.mean([x[f] >= r[f] for x in Nd])) for r in real} for f in ("S2", "S4", "S7", "S7r")}
    out["morph_fit_rms_log_median"] = float(np.median([r["morph_rms"] for r in R if r.get("morph_rms") is not None]))
    (res / "s7_retest_summary.json").write_text(json.dumps(out, indent=1, default=float))
    f = lambda d: "%.3f [%.3f, %.3f]" % (d["auc"], d["ci"][0], d["ci"][1])
    fp = lambda d: "%.3f [%.3f, %.3f] (%d/%d, p=%.2f)" % (d["value"], d["ci"][0], d["ci"][1], d["wins"], d["n_pairs"], d["binom_p"] if d["binom_p"] is not None else 1.0) if d else "-"
    fd = lambda d: "%+.3f [%+.3f, %+.3f]" % (d["diff"], d["ci"][0], d["ci"][1])
    print(json.dumps(out["n"]))
    for k, v in bal.items():
        print("balance", k, json.dumps(v))
    for v, o in out["features"].items():
        print(v, "PASS" if o["PASS"] else "FAIL", o["criteria"], "| P1", f(o["P1_host_only_vs_MN"]), "| P2", fd(o["P2_delta_MN_minus_own"]),
              "| P3", fp(o["P3_lowsn_paired"]), "| P4", fp(o["P4_zero_paired"]), "| B vs MN", f(o["setB_vs_MN"]),
              "| B vs own", f(o["setB_vs_own_hosts"]), "| paired", fp(o["paired_setB"]))
    print("S7r - S7 (B vs MN)", fd(out["S7r_minus_S7_setB_vs_MN"]))
    for nm, o in out["stacks"].items():
        print(nm, {k: (f(x) if isinstance(x, dict) and "auc" in x else x) for k, x in o.items()})
    for k, v in out["stack_diffs"].items():
        print(k, fd(v))
    print("real single", json.dumps(out["real_single"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cells", "eval", "eval2"], required=True)
    ap.add_argument("--S", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", default=str(Path(__file__).resolve().parent / "results"))
    a = ap.parse_args()
    {"cells": stage_cells, "eval": stage_eval, "eval2": stage_eval2}[a.stage](a)


if __name__ == "__main__":
    main()
