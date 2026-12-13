"""Score v2.2 ranked_v22 field flags with the FROZEN v3 ensemble (v3/results/v3_model_B3.json). No refit, no
threshold change, no member change (PREDECLARATION_v3.md A-2, B3).

Per flag (full L3 coadds with the cell's empirical PSF only; NPZ / PSF-fallback flags are listed as NOT SCORED:
outside the model's calibration domain, and the lead rule is never Gaussian PSFs):
  * D7 output REUSED from ranked_v22: cascade.gated and cascade.ensemble (median dBIC, theta_E, counter LLR, per-jitter
    scores -> stability = fraction of jitter scores > 0); nothing in the ensemble is refitted;
  * v3 stage-1 features recomputed (v3core.process: one v2.1 stage-1 fit, colour channel, rival/parity on gated);
  * v1 on the same pixels (run_v3.v1_score), the lens-host prior top-fraction (hostprior colours + catalogue, the frozen
    standardiser and weights, against the frozen field scores), S2/S4 (add_sigs_v3.signatures).
Output per flag: P(lens) (calibrated, calib class balance), the 1e-3-prevalence posterior, pass at the frozen threshold,
the v2 stability. Order: ranked_v22 rank (median dBIC if gated else stage-1 dBIC), highest first, grouped by cell.

  python score_flags_v3.py --ranked R_A.jsonl R_B.jsonl --data DIR [DIR ...] --cache DIR --prior PRIOR_FROZEN.json
                           --model MODEL.json --out OUT.jsonl [--part k/n] [--limit N] [--flag-cache ROOT]
With --flag-cache, cells captured by flag_cache_v3.py (coadd-free cache; equivalence-checked against the coadds) are
scored from the cache; a cell with coadds in --data and no cache entry is still scored from its coadds.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3core as W          # noqa: E402
import v2core as V          # noqa: E402
import hostprior as HP      # noqa: E402
import ensemble as EN       # noqa: E402
import add_sigs_v3 as AS    # noqa: E402
import run_v3 as RV         # noqa: E402
sys.path.insert(0, str(HERE.parent))
import recid                # noqa: E402  "key" is written as "cand_id" (secret-scan false positive, Ops 12 Dec)

C = V.C


def jdump(o):
    return json.dumps(recid.to_disk(o), default=lambda v: v.item() if hasattr(v, "item") else str(v))


def rank_score(r):
    c = r.get("cascade") or {}
    e = c.get("ensemble") or {}
    if c.get("gated") and e.get("score") is not None:
        return e["score"]
    return (c.get("stage1") or {}).get("score") or -1e30


def load_ranked(files, known=None):
    """ranked_v22 shards (later files win on key clashes) -> (to_score, controls, no_position) via
    field_controls.split_field (Ops, 12 Dec 2026):
      * new candidates, ranked highest first, field rank _rank 1..n (the only records that are field flags and the only
        ones counted in field FPR / candidate tallies);
      * flags within 3" of a catalogued known lens (ECLIPSE / SIMBAD), role "known lens (catalogued)" with known_id and
        separation: scored, but reported apart as a recall result (_rank None, never a field flag);
      * known-lens controls (e.g. the L013749 review stub 054m53x61y64_2) and records without ra/dec: not scored here,
        written to the controls output (known_v3 scores the control lenses as known lenses)."""
    import field_controls as FCTL
    recs = {}
    for f in files:
        for l in Path(f).read_text().splitlines():
            if l.strip():
                r = recid.from_disk(json.loads(l))
                recs[r["key"]] = r
    new, recovered, controls, nopos = FCTL.split_field(list(recs.values()), known)
    new = sorted(new, key=lambda r: -rank_score(r))
    for i, r in enumerate(new):
        r["_rank"] = i + 1
    recovered = sorted(recovered, key=lambda r: -rank_score(r))
    for r in recovered:
        r["_rank"] = None
    return new + recovered, controls, nopos


def kind(r):
    """Output fields that say what the record is: a new field candidate ("flag") or a recovered catalogued lens."""
    import field_controls as FCTL
    if r.get("role") == FCTL.KNOWN_ROLE:
        return {"type": FCTL.KNOWN_ROLE, "known_id": r.get("known_id"), "known_sep_as": r.get("known_sep_as"),
                "known_source": r.get("known_source"), "known_type": r.get("known_type"),
                "match_radius_as": r.get("match_radius_as"), "field_rank": None,
                "note": "recovered known lens: a recall result, not a field flag; excluded from field FPR and "
                        "candidate tallies"}
    return {"type": "flag", "field_rank": r.get("_rank")}


def controls_path(out):
    out = Path(out)
    return out.with_name(out.stem + "_controls" + out.suffix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", nargs="+", required=True, help="ranked_v22 shards; later files win on key clashes")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--prior", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--flag-cache")
    a = ap.parse_args()
    import bright_topup as BT
    cells = BT.cells_with_coadds(a.data)
    cached = set()
    if a.flag_cache:
        import flag_cache_v3 as FC
        cached = set(FC.cells_in(a.flag_cache))
    model, _ = EN.load(a.model)
    fz = json.loads(Path(a.prior).read_text())
    st = {k: tuple(v) for k, v in fz["standardiser"].items()}
    w = HP.WEIGHTS[fz["chosen"]]
    ref = np.array(fz["field_scores_sorted"])
    flags, controls, nopos = load_ranked(a.ranked)
    out = Path(a.out)
    done = {recid.from_disk(json.loads(l))["key"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    k, n = (int(v) for v in a.part.split("/"))
    if k == 0:      # controls go to their own file, never into the flag output
        with open(controls_path(out), "w") as ch:
            for r in controls:
                ch.write(jdump({"key": r["key"], "cell": r.get("cell"), "label": r.get("label"),
                                "type": "known-lens-control", "role": r.get("role"),
                                "control_of": r.get("control_of"),
                                "status": "NOT A FIELD FLAG: known-lens control; excluded from the field ranking, "
                                          "counts and FPR/recall tallies; scored as a known lens by known_v3"})
                         + "\n")
            for r in nopos:
                ch.write(jdump({"key": r["key"], "cell": r.get("cell"), "label": r.get("label"),
                                "type": "no position", "status": "NOT SCORED: no ra/dec, so it cannot be cross-matched "
                                                                 "to the known-lens list; never a new candidate"}) + "\n")
    fh = open(out, "a")
    scorable = []
    for r in flags:
        if r["key"] in done:
            continue
        if not str(r.get("psf_kind") or "").startswith("cell empirical PSF") or (r["cell"] not in cells and r["cell"] not in cached):
            if k == 0:
                if str(r.get("psf_kind") or "").startswith("cell empirical PSF"):
                    why = ("NOT SCORED: no coadds and no flag-cache entry for this cell (cells with a Gaussian "
                           "CellContext PSF, e.g. 054m53x58y60, were not cached: outside the v3 calibration domain)")
                else:
                    why = ("NOT SCORED: %s (outside the v3 calibration domain: full coadds with empirical PSF and "
                           "err maps only)" % (r.get("psf_kind") or r.get("source")))
                fh.write(jdump({"key": r["key"], "cell": r["cell"], "label": r["label"], **kind(r),
                                "status": why}) + "\n")
            continue
        scorable.append(r)
    fh.flush()
    # cells ordered by their best-ranked flag; flags inside a cell by rank; parts split by cell
    order = []
    for r in scorable:
        if r["cell"] not in order:
            order.append(r["cell"])
    order = [c for j, c in enumerate(order) if j % n == k]
    cuts = RV.v1_cuts()
    m = 0
    for cell in order:
        todo = [r for r in scorable if r["cell"] == cell]
        if cell in cached:
            fc = FC.load(a.flag_cache, cell)
            sig, src = fc.meta["v1_sig_px"], "flag cache %s" % a.flag_cache
        else:
            ctx = V.CellContext(cells[cell], cell, cache_dir=a.cache)
            gauss = {b: i.get("kind") for b, i in ctx.psf_info.items() if i.get("kind") != "empirical"}
            if gauss:   # ranked_v22's psf_kind label is not enough: CellContext fell back to a Gaussian here
                for r in todo:
                    fh.write(jdump({"key": r["key"], "cell": cell, "label": r["label"], **kind(r),
                                    "status": "NOT SCORED: CellContext PSF not empirical %s (outside the v3 "
                                              "calibration domain)" % gauss}) + "\n")
                ctx = None
                continue
            cl = ctx.cell
            psf1 = C.measure_psf(cl, ctx.cat, {**cl.img, "stack": cl.stack})
            sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / cl.pix for b, v in psf1.items()}
            lab2i = {int(l): i for i, l in enumerate(ctx.cat["label"])}
            src = "coadds %s" % cells[cell]
        for r in todo:
            if a.limit is not None and m >= a.limit:
                break
            t0 = time.time()
            x, y = float(r["x"]), float(r["y"])
            if cell in cached:
                if int(r["label"]) not in fc.flags:
                    fh.write(jdump({"key": r["key"], "cell": cell, "label": r["label"], **kind(r),
                                    "status": "NOT SCORED: not in the flag cache"}) + "\n")
                    continue
                ctx = fc.context(r["label"])
                cl = ctx.cell
                if (ctx.x, ctx.y) != (x, y):
                    raise ValueError("flag cache centre differs from ranked_v22 for %s" % r["key"])
                fl = ctx.flag
                cat_row = None if fl["kron_abmag"] is None else (fl["kron_abmag"], fl["fluxfrac_radius_50"])
            else:
                i = lab2i.get(int(r["label"]))
                cat_row = None if i is None else (float(ctx.cat["kron_abmag"][i]),
                                                  float(ctx.cat["fluxfrac_radius_50"][i]))
            s1 = W.process(ctx, x, y)
            col = HP.colours(cl.img, ctx.psf, x, y)
            feats = HP.arrays([{"m146": cat_row[0], "r50": cat_row[1], **col}]) if cat_row is not None else None
            pscore = float(HP.score(feats, st, w)[0]) if feats is not None else None
            tf = float(1.0 - np.searchsorted(ref, pscore, side="right") / len(ref)) if pscore is not None else 1.0
            rec = {"key": r["key"], **kind(r), "cell": cell, "pixels": src,
                   "host": {"label": int(r["label"]), "x": x, "y": y, "mag_f146": r.get("mag_f146"),
                            "prior": {"score": pscore, "top_frac": tf}},
                   "res": {"stage1": s1, "gated": bool((r.get("cascade") or {}).get("gated")),
                           "ensemble": (r.get("cascade") or {}).get("ensemble"),
                           "d7_source": "ranked_v22 (reused, not refitted)"},
                   "v1": RV.v1_score(cl, x, y, sig, cuts),
                   "sigs": AS.signatures(ctx, x, y)}
            sc = model.score(rec, tf)
            f = EN.features(rec)
            rec["v3_out"] = {"score": sc, "p_lens_calib": float(1 / (1 + np.exp(-sc))),
                             "p_lens_prev1e-3": model.posterior(sc), "pass": bool(sc >= model.thr[model.use]),
                             "threshold": model.thr[model.use], "v2_stability": f.get("v2_stab"),
                             "seconds": time.time() - t0,
                             "note": "NOT A DETECTION CLAIM unless pass; P(lens) calibrated on training injections"}
            fh.write(jdump(rec) + "\n")
            fh.flush()
            m += 1
            print("%s %s P %.3g pass %s %.0f s" % (r["key"], ("rank %d" % r["_rank"]) if r["_rank"] else
                                                  "KNOWN %s" % r.get("known_id"), rec["v3_out"]["p_lens_calib"],
                                                     rec["v3_out"]["pass"], rec["v3_out"]["seconds"]), flush=True)
        ctx = fc = None
        if a.limit is not None and m >= a.limit:
            break
    fh.close()


if __name__ == "__main__":
    main()
