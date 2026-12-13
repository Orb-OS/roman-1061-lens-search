"""Run detector v3 (with v1 and v2.1 decisions on the same pixels) on one cell. Writes JSONL (resumable by key).

Records (type):
  inj        TRAINING cells only: an ECLIPSE-matched injection (inject_v3) on a prior-top-25% host at each THETA_GRID
             value; inj_real: --n-real more per host at a real-like (log-normal) theta_E. 'half' = fit|calib|eval (hosts
             split in thirds; null hosts split the same way)
  null_top   un-injected hosts drawn from the prior top 25% (TOP_FRAC: the population v3 scans)
  null_all   un-injected hosts drawn from the whole v2 host list
Every record carries: res (v3core.cascade: stage-1 v2 record + v3 features, v2.2 ensemble if gated), v1 {passes_v1, ...}, prior {score, top_frac}.
Hosts within 8" of any ECLIPSE object are excluded from all three (inject_v2.near_eclipse).

  python run_v3.py --data DIR --cell C --split train|heldout --prior FROZEN.json --field FIELD.jsonl --cache DIR
                   --out FILE.jsonl [--n-inj-hosts 16] [--n-top 30] [--n-all 20]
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
import inject_v2 as I2      # noqa: E402
import inject_v3 as I3      # noqa: E402
import hostprior as HP      # noqa: E402
import select_cuts          # noqa: E402

C = V.C
SEEDS = {"train": 20261216, "heldout": 20261217}
V1_HALF = int(round(C.HALF_AS / V.PIX))


def jdump(o):
    return json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


def v1_cuts():
    return json.loads((V.EXP / "calibration" / "cuts.json").read_text())["cuts"]


def v1_score(cl, x, y, sig, cuts, stamps=None):
    """v1 on the same pixels: cell.process_host (+ injection cropped to v1's 8" box, stack by cell.py's weights)."""
    inj = None
    if stamps is not None:
        o = V.HALF - V1_HALF
        crop = {b: s[o:o + 2 * V1_HALF + 1, o:o + 2 * V1_HALF + 1] for b, s in stamps.items()}
        num = den = 0.0
        for b in C.DETECT:
            e, _ = cl.cutout(cl.err[b], x, y, V1_HALF)
            w = np.where(np.isfinite(e) & (e > 0), 1.0 / np.maximum(e.astype(float), 1e-12) ** 2, 0)
            num = num + w * crop[b]
            den = den + w
        crop["stack"] = np.where(den > 0, num / np.maximum(den, 1e-30), 0)
        inj = crop
    r = C.process_host(cl, x, y, sig, inject=inj) or {"status": "none"}
    arcs = r.get("arcs", [])
    return {"status": r.get("status"), "passes_v1": bool(any(select_cuts.passes(a, cuts) for a in arcs)),
            "n_arcs_geom": len(arcs), "max_sn_int": max((a.get("sn_int", 0) for a in arcs), default=None)}


def prior_table(field_file, frozen, cell):
    fz = json.loads(Path(frozen).read_text())
    st = {k: tuple(v) for k, v in fz["standardiser"].items()}
    w = HP.WEIGHTS[fz["chosen"]]
    ref = np.array(fz["field_scores_sorted"])
    rows = [json.loads(l) for l in Path(field_file).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["cell"] == cell]
    s = HP.score(HP.arrays(rows), st, w)
    tops = 1.0 - np.searchsorted(ref, s, side="right") / len(ref)     # fraction of the field scoring above s
    return {r["label"]: {"score": float(si), "top_frac": float(t)} for r, si, t in zip(rows, s, tops)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--split", choices=list(SEEDS), required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--field", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-inj-hosts", type=int, default=16)
    ap.add_argument("--n-top", type=int, default=30)
    ap.add_argument("--n-all", type=int, default=20)
    ap.add_argument("--n-real", type=int, default=2, help="real-like theta_E injections per injection host")
    a = ap.parse_args()
    if a.split == "train" and a.cell not in I3.TRAIN_CELLS:
        raise SystemExit("injections are allowed in training cells only")
    if a.split == "heldout" and a.cell not in I3.HELDOUT_CELLS:
        raise SystemExit("not a held-out cell")
    ctx = V.CellContext(a.data, a.cell, cache_dir=a.cache)
    cl = ctx.cell
    psf1 = C.measure_psf(cl, ctx.cat, {**cl.img, "stack": cl.stack})
    sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / cl.pix for b, v in psf1.items()}
    cuts = v1_cuts()
    pri = prior_table(a.field, a.prior, a.cell)
    cat = ctx.cat
    lab2i = {int(l): i for i, l in enumerate(cat["label"])}
    labels = np.array(sorted(pri))
    idx = np.array([lab2i[l] for l in labels])
    keep = np.array([I2.edge_ok(ctx, i) for i in idx]) & ~I2.near_eclipse(ctx, idx)
    labels, idx = labels[keep], idx[keep]
    tf = np.array([pri[l]["top_frac"] for l in labels])
    cx, cy = int(a.cell[-5:-3]), int(a.cell[-2:])
    rng = np.random.default_rng([SEEDS[a.split], cx, cy])
    top10, top25 = idx[tf < 0.10], idx[tf < 0.25]
    null_top = rng.choice(top25, size=min(a.n_top, len(top25)), replace=False)
    null_all = rng.choice(idx, size=min(a.n_all, len(idx)), replace=False)
    inj_hosts = rng.choice(top25, size=min(a.n_inj_hosts, len(top25)), replace=False) if a.split == "train" else []
    # three disjoint host splits (Ops, 11 Dec): 'fit' trains the stacking model, 'calib' calibrates it and sets the
    # operating threshold, 'eval' reports injection recall. Null hosts are split the same way.
    SPL = ("fit", "calib", "eval")
    half = {int(i): SPL[k % 3] for k, i in enumerate(inj_hosts)}
    nsplit = {}
    for arr in (null_top, null_all):
        for k, i in enumerate(arr):
            nsplit.setdefault(int(i), SPL[k % 3])
    psfs, psf_src = I2.partner_psf(ctx, a.cache)
    out = Path(a.out)
    done = {json.loads(l)["key"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    fh = open(out, "a")
    print(a.cell, a.split, "field hosts %d, top10 %d, top25 %d; null_top %d null_all %d inj hosts %d; PSF %s" % (
        len(idx), len(top10), len(top25), len(null_top), len(null_all), len(inj_hosts), W.psf_kinds(ctx)), flush=True)

    def hostinfo(i):
        l = int(cat["label"][i])
        return {"label": l, "mag_f146": float(cat["kron_abmag"][i]), "x": float(cat["x_centroid"][i]),
                "y": float(cat["y_centroid"][i]), "prior": pri[l]}

    def emit(key, rec):
        rec.update(key=key, cell=a.cell, split=a.split)
        fh.write(jdump(rec) + "\n")
        fh.flush()

    t0 = time.time()
    jobs = []
    for i in inj_hosts:
        for te in I3.THETA_GRID:
            jobs.append(("inj", int(i), te))
        for k in range(a.n_real):
            jobs.append(("inj_real", int(i), k))
    for i in null_top:
        jobs.append(("null_top", int(i), None))
    for i in null_all:
        jobs.append(("null_all", int(i), None))
    # interleave so a partial run still has every type
    order = sorted(range(len(jobs)), key=lambda k: (k * 7919) % len(jobs))
    for n, k in enumerate(order):
        typ, i, te = jobs[k]
        key = "%s:%d" % (typ, i) + (":%.2f" % te if typ == "inj" else (":%d" % te if typ == "inj_real" else ""))
        if key in done:
            continue
        h = hostinfo(i)
        x, y = h["x"], h["y"]
        if typ in ("inj", "inj_real"):
            if typ == "inj":
                r2 = np.random.default_rng([SEEDS[a.split], cx, cy, i, int(round(te * 100))])
                tE = te
            else:
                r2 = np.random.default_rng([SEEDS[a.split], cx, cy, i, 1000 + te])
                tE = I3.draw_theta_real(r2)
            stamps, p, _ = I3.injection_for_host(ctx, i, tE, r2, psfs)
            res = W.cascade(ctx, x, y, inject=stamps)
            emit(key, {"type": typ, "half": half[i], "host": h, "truth": p, "psf_render": psf_src, "res": res,
                       "v1": v1_score(cl, x, y, sig, cuts, stamps)})
        else:
            emit(key, {"type": typ, "half": nsplit.get(i, "eval"), "host": h, "res": W.cascade(ctx, x, y),
                       "v1": v1_score(cl, x, y, sig, cuts)})
        print("%s %d/%d %s %.0f s" % (a.cell, n + 1, len(jobs), key, time.time() - t0), flush=True)
    fh.close()


if __name__ == "__main__":
    main()
