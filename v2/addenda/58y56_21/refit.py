"""054m53x58y56_21 own-cell PSF refit (PREDECLARATION.md in this folder, sha256 1ce2c035...; instructed by Ops).

Glue only. Committed code is used unchanged: v2/score_wide.WideContext loads the ranged-read wide cutout with its
err arrays (noise calibrated on the cutout, v2core.noise_calib); the own-cell PSF from psf_cell_stars.py build
overrides the cutout PSF per band exactly as score_wide.py --psf and run_bar.py's L013749 run do; then the frozen
v2.2 v2core.cascade (T_GATE = 0; D7 5-jitter ensemble if gated) and v2core.decide_cascade. Features are taken
with ranked_v22.features. Optional (--v3): the frozen v3 model on the same context, as score_flags_v3.py lines
202-221 do per flag, labelled cutout-domain (outside v3's calibration domain).

Run through run.py (thread and priority limits):
  python -I run.py refit --wide WIDE.npz --cat CAT.parquet --label 21 --psf PSF.npz --cache V2WORK
                         --r2 ranked_v22_r2_merged.jsonl --out RESULT.json [--v3 --prior PRIOR.json --model MODEL.json]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2]
sys.path.insert(0, str(EXP / "v2"))
sys.path.insert(0, str(EXP))
import recid                # noqa: E402
import v2core as V          # noqa: E402
import score_wide as SW     # noqa: E402
import ranked_v22 as RK     # noqa: E402

C = V.C
HOST = "054m53x58y56_21"
BEFORE_THETA = 1.193
T_HOLD = 5000.0             # D8-frozen detection threshold, as named in the predeclaration


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def outcome(feat, thetas):
    g, med, th = feat["gated"], feat["dbic_median"], feat["theta_e"]
    if not g or med is None or med <= 0:
        return "DROPS", None
    half = 0.5 * (max(thetas) - min(thetas)) if thetas else 0.0
    tol = max(0.15, half)
    shift = abs(th - BEFORE_THETA)
    if med >= T_HOLD and shift <= tol:
        return "HOLDS UP", {"tol": tol, "shift": shift, "half_range": half}
    return "WEAKENED", {"tol": tol, "shift": shift, "half_range": half}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide", required=True)
    ap.add_argument("--cat", required=True)
    ap.add_argument("--label", type=int, required=True)
    ap.add_argument("--psf", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--r2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--v3", action="store_true")
    ap.add_argument("--prior")
    ap.add_argument("--model")
    a = ap.parse_args()
    t0 = time.time()
    cat = C.load_catalogue(a.cat)
    ctx = SW.WideContext(a.wide, cat, a.label, a.cache)
    cutout_psf_info = {b: dict(v) for b, v in ctx.psf_info.items()}
    z = np.load(a.psf)
    for b in list(ctx.psf):
        if b in z.files:
            ctx.psf[b] = z[b].astype(np.float64)
            ctx.psf_info[b] = {"kind": "own-cell empirical (%s)" % Path(a.psf).name, "n_stars": None,
                               "fwhm_as": V.psf_fwhm(ctx.psf[b])}
    missing = [b for b in ctx.psf if b not in z.files]
    casc = V.cascade(ctx, ctx.x, ctx.y)
    dec = V.decide_cascade(casc)
    rec = {"key": HOST, "cascade": casc, "psf_kind": "own-cell empirical PSF (ranged-read star stamps) + wide err cutout"}
    feat = RK.features(rec)
    ens = casc.get("ensemble") or {}
    thetas = ens.get("theta_es") or []
    word, rule = outcome(feat, thetas)

    # before (r2) and the 53 empirical-PSF flags (report only, no re-rank)
    before, emp = None, []
    for line in Path(a.r2).read_text().splitlines():
        if not line.strip():
            continue
        r = recid.from_disk(json.loads(line))
        if r["key"] == HOST:
            before = r
        elif r.get("psf_group") == "empirical PSF":
            emp.append(RK.features(r)["rank_score"])
    fb = RK.features(before)
    fb["theta_es"] = ((before["cascade"].get("ensemble") or {}).get("theta_es"))
    emp = sorted(emp, reverse=True)
    pos = 1 + sum(1 for s in emp if s > feat["rank_score"])

    out = {"cand_id": HOST, "label_note": "addendum refit; NOT A DETECTION CLAIM; selection effect: host chosen for its "
                                          "high r2 score (see PREDECLARATION.md)",
           "predeclaration_sha256": sha(HERE / "PREDECLARATION.md"),
           "inputs": {"wide": a.wide, "wide_sha256": sha(a.wide), "cat": a.cat, "cat_sha256": sha(a.cat),
                      "psf": a.psf, "psf_sha256": sha(a.psf), "r2": a.r2, "r2_sha256": sha(a.r2),
                      "v2core_sha256": sha(V.__file__), "score_wide_sha256": sha(SW.__file__),
                      "ranked_v22_sha256": sha(RK.__file__)},
           "version": V.VERSION, "T_gate": V.T_GATE,
           "cutout_shape": list(ctx.cell.shape), "centre_in_cutout": [ctx.x, ctx.y],
           "err_kind": ctx.cell.err_kind, "noise": ctx.noise, "psf_info": ctx.psf_info,
           "psf_bands_not_overridden": missing, "cutout_star_psf_info_before_override": cutout_psf_info,
           "n_stars_in_cutout": ctx.n_stars_in_cutout,
           "after": {**feat, "theta_es": thetas, "jitter_scores": ens.get("scores"), "decision": dec},
           "before": fb,
           "outcome": word, "outcome_rule_numbers": rule,
           "position_vs_53_empirical": {"n": len(emp), "position_if_inserted": pos,
                                        "top": emp[:5], "note": "report only; the list is not re-ranked"},
           "cascade": casc}
    if a.v3:
        out["v3"] = v3_score(ctx, cat, a.label, casc, a.prior, a.model)
    out["seconds"] = time.time() - t0
    Path(a.out).write_text(json.dumps(recid.to_disk(out), indent=1,
                                      default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)))
    print(json.dumps({"outcome": word, "rule": rule, "after": {k: feat[k] for k in (
        "gated", "dbic_stage1", "dbic_median", "theta_e", "counter_llr", "colour", "tangential", "curvature",
        "multiply_imaged")}, "theta_es": thetas, "decision": dec, "pos_vs_emp": pos, "v3": out.get("v3")},
        default=str, indent=1))


def v3_score(ctx, cat, label, casc, prior, model_path):
    """score_flags_v3.py's per-flag path (lines 202-221) on this context; D7 output reused from this refit."""
    sys.path.insert(0, str(EXP / "v3"))
    import v3core as W
    import hostprior as HP
    import ensemble as EN
    import add_sigs_v3 as AS
    import run_v3 as RV
    model, _ = EN.load(model_path)
    fz = json.loads(Path(prior).read_text())
    st = {k: tuple(v) for k, v in fz["standardiser"].items()}
    w = HP.WEIGHTS[fz["chosen"]]
    ref = np.array(fz["field_scores_sorted"])
    cl = ctx.cell
    x, y = ctx.x, ctx.y
    i = int(np.where(cat["label"] == label)[0][0])
    cat_row = (float(cat["kron_abmag"][i]), float(cat["fluxfrac_radius_50"][i]))
    psf1 = C.measure_psf(cl, ctx.cat, {**cl.img, "stack": cl.stack})
    sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / cl.pix for b, v in psf1.items()}
    s1 = W.process(ctx, x, y)
    col = HP.colours(cl.img, ctx.psf, x, y)
    feats = HP.arrays([{"m146": cat_row[0], "r50": cat_row[1], **col}])
    pscore = float(HP.score(feats, st, w)[0])
    tf = float(1.0 - np.searchsorted(ref, pscore, side="right") / len(ref))
    rec = {"key": HOST, "res": {"stage1": s1, "gated": bool(casc.get("gated")), "ensemble": casc.get("ensemble"),
                                "d7_source": "this refit (own-cell PSF, wide err cutout)"},
           "host": {"label": label, "x": x, "y": y, "prior": {"score": pscore, "top_frac": tf}},
           "v1": RV.v1_score(cl, x, y, sig, RV.v1_cuts()),
           "sigs": AS.signatures(ctx, x, y)}
    sc = model.score(rec, tf)
    f = EN.features(rec)
    return {"score": sc, "p_lens_calib": float(1 / (1 + np.exp(-sc))), "p_lens_prev1e-3": model.posterior(sc),
            "pass": bool(sc >= model.thr[model.use]), "threshold": model.thr[model.use], "v2_stability": f.get("v2_stab"),
            "prior_top_frac": tf, "v1_passes": rec["v1"].get("passes_v1"),
            "domain": "CUTOUT-DOMAIN: ranged-read wide cutout with own-cell PSF, not full coadds; outside v3's "
                      "calibration domain (report only)",
            "prior_sha256": sha(prior), "model_sha256": sha(model_path)}


if __name__ == "__main__":
    main()
