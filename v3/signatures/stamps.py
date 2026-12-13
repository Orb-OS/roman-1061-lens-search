"""Host-subtracted residual stamps for the pixel-signature study (PIXEL_SIGNATURES.md).

Residuals come from detector v2's stage-1 host fit (v2core.stage_host: double Sersic on the detection stack with
iterative positive clipping, empirical PSF), with per-band host amplitudes and backgrounds re-solved at the
stage-1 shape exactly as v3core.ColourChannel does. Nothing in v2/v3 is modified; they are imported.

Per host the stamp holds, on the fit box (2B+1 px, B = ceil(3.4"/PIX), centred on the catalogue centre):
  res[6,n,n]  residual per band (f062 f106 f146 f158 f213 stack), MJy/sr, 0 where invalid
  err[6,n,n]  per-pixel sigma = sqrt((s*err)^2 + (EPS*host)^2), inf where invalid (v2's noise model)
  host[n,n]   stack host model;  valid[n,n]
  meta        xc, yc (fitted host centre, stamp px), psf FWHM per band, noise f and sm_ratio per band
plus v1's arc S/N on the same (injected) pixels: cell.process_host on the stack (all arcs, and the adopted-cuts pass).

  python stamps.py --plan PLAN.json --out DIR      (one process; set OMP/OPENBLAS threads to 1 outside)
PLAN.json: {cell: {"data": dir, "hosts": [{key, type, x, y, [truth], [v2_score], [split]}]}}
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
sys.path.insert(0, str(EXP / "v2"))
sys.path.insert(0, str(EXP))
import v2core as V          # noqa: E402
import inject_v2 as IJ      # noqa: E402
import select_cuts          # noqa: E402

C = V.C
SB = list(V.BANDS) + ["stack"]


def stack_inject(stamps, ctx, x, y):
    """Inverse-variance detection-stack injection (as v2core.HostData and cell.Cell build the stack)."""
    cl = ctx.cell
    num = den = 0.0
    for b in C.DETECT:
        if b in stamps:
            e, _ = cl.cutout(cl.err[b], x, y, V.HALF)
            e = e.astype(np.float64)
            w = np.where(np.isfinite(e) & (e > 0), 1.0 / np.maximum(e, 1e-12) ** 2, 0)
            num = num + w * stamps[b]
            den = den + w
    return np.where(den > 0, num / np.maximum(den, 1e-30), 0)


def v1_score(ctx, x, y, inject, cuts, sig):
    """v1 arc S/N on the same pixels, exactly as search.py: cell.process_host (geometry-passing arcs, moment-FWHM
    Gaussian sigmas from cell.measure_psf), v1 score = max sn_int over those arcs, passes_v1 with the adopted cuts."""
    h1 = int(round(C.HALF_AS / ctx.cell.pix))
    inj = None
    if inject is not None:
        o = V.HALF - h1
        sl = (slice(o, o + 2 * h1 + 1), slice(o, o + 2 * h1 + 1))
        inj = {b: v[sl] for b, v in inject.items()}
    r = C.process_host(ctx.cell, x, y, sig, inject=inj)
    if r.get("status") != "ok":
        return {"status": r.get("status")}
    arcs = r["arcs"]
    return {"status": "ok", "max_sn_int": max([a["sn_int"] for a in arcs], default=0.0),
            "passes_v1": bool(any(select_cuts.passes(a, cuts) for a in arcs))}


def residual_stamp(ctx, x, y, inject=None):
    t0 = time.time()
    hd = V.HostData(ctx, x, y, inject)
    if not hd.ok:
        return None, hd.status
    hp, him, hres, snr = V.stage_host(hd)
    m = V.Model(hd, "host", tuple(ctx.bands) + ("stack",), hd.fitmask())
    m.set_weights(None)
    _, amps = m.solve(hp, full=True)
    ims = m.images(hp, amps)
    B = hd.B
    c0 = int(round(hd.yc0)), int(round(hd.xc0))
    sl = (slice(c0[0] - B, c0[0] + B + 1), slice(c0[1] - B, c0[1] + B + 1))
    valid = hd.allvalid[sl]
    n = 2 * B + 1
    res = np.zeros((6, n, n), np.float32)
    err = np.full((6, n, n), np.inf, np.float32)
    for k, b in enumerate(SB):
        if b not in hd.D:
            continue
        host = ims[b]["host"]
        r = hd.D[b] - host - ims[b]["bg"]
        e = np.sqrt(hd.E[b] ** 2 + (V.EPS * host) ** 2)
        res[k] = np.where(valid, r[sl], 0.0)
        err[k] = np.where(valid & np.isfinite(e[sl]), e[sl], np.inf)
    xc = hd.xc0 + hp[0] / V.PIX - (c0[1] - B)
    yc = hd.yc0 + hp[1] / V.PIX - (c0[0] - B)
    meta = {"xc": float(xc), "yc": float(yc), "host_q": float(hp[4]), "host_phi": float(hp[5]),
            "host_re1": float(np.exp(hp[2])), "fwhm": {b: float(ctx.psf_info[b]["fwhm_as"]) for b in SB},
            "noise_f": {b: float(ctx.noise[b]["f"]) for b in SB},
            "sm_ratio": {b: float(ctx.noise[b].get("sm_ratio", 0.5)) for b in SB}, "fit_seconds": time.time() - t0}
    return {"res": res, "err": err, "host": ims["stack"]["host"][sl].astype(np.float32), "valid": valid,
            "ext": hd.ext[sl]}, meta


THETA_PRIOR = (np.log(0.85), 0.45, 0.3, 2.5)     # lognormal median 0.85", clipped to 0.3-2.5" (see PIXEL_SIGNATURES.md)


def extra_hosts(ctx, spec):
    """Extra nulls (v1 host population, edge- and ECLIPSE(8")-excluded) and extra injections on red matched hosts
    with theta_E drawn from the realistic prior; seeded per cell."""
    rng = np.random.default_rng(int(ctx.name[-5:].replace("x", "").replace("y", "")) + 20261211)
    used = {int(h.get("label", -1)) for h in spec["hosts"]}
    out = []
    if spec.get("extra_nulls"):
        idx = [i for i in IJ.all_hosts(ctx) if int(ctx.cat["label"][i]) not in used]
        for i in rng.choice(idx, min(spec["extra_nulls"], len(idx)), replace=False):
            out.append({"key": "xnull:%d" % ctx.cat["label"][i], "type": "null_extra", "label": int(ctx.cat["label"][i]),
                        "x": float(ctx.cat["x_centroid"][i]), "y": float(ctx.cat["y_centroid"][i]),
                        "mag_f146": float(ctx.cat["kron_abmag"][i])})
    if spec.get("extra_inj"):
        idx, _ = IJ.matched_hosts(ctx)
        mu, sd, lo, hi = THETA_PRIOR
        for j in range(spec["extra_inj"]):
            i = int(rng.choice(idx))
            te = float(np.clip(np.exp(rng.normal(mu, sd)), lo, hi))
            hq = 1.0 - float(ctx.cat["ellipticity"][i]) if np.isfinite(ctx.cat["ellipticity"][i]) else 0.8
            hphi = np.radians(float(ctx.cat["orientation_pix"][i])) if np.isfinite(ctx.cat["orientation_pix"][i]) else 0.0
            p = IJ.draw_params(rng, te, hq, hphi)
            out.append({"key": "xinj:%d:%d" % (ctx.cat["label"][i], j), "type": "inj_prior", "label": int(ctx.cat["label"][i]),
                        "x": float(ctx.cat["x_centroid"][i]), "y": float(ctx.cat["y_centroid"][i]), "truth": p})
    return out


def run_cell(cell, spec, out, cache, cuts, partner_cache):
    outf = Path(out) / ("%s.npz" % cell)
    metaf = Path(out) / ("%s.json" % cell)
    if outf.exists() and metaf.exists():
        print(cell, "done already", flush=True)
        return
    t0 = time.time()
    ctx = V.CellContext(spec["data"], cell, cache_dir=cache)
    print(cell, "loaded %.0f s" % (time.time() - t0), flush=True)
    psf_partner = None
    pm = C.measure_psf(ctx.cell, ctx.cat, {**ctx.cell.img, "stack": ctx.cell.stack})
    sig1 = {b: (v["fwhm_as"] or 0.25) / 2.355 / ctx.cell.pix for b, v in pm.items()}
    arrs = {"res": [], "err": [], "host": [], "valid": [], "ext": []}
    metas = []
    hosts = list(spec["hosts"]) + extra_hosts(ctx, spec)
    for h in hosts:
        inject = None
        if h.get("truth"):
            if psf_partner is None:
                psf_partner, _ = IJ.partner_psf(ctx, partner_cache)
            c, cen = ctx.cell.cutout(ctx.cell.img["f146"], h["x"], h["y"], V.HALF)
            if c is None:
                continue
            inject = IJ.render(c.shape, cen[0], cen[1], h["truth"], psf_partner, ctx.bands)
            inject["stack"] = stack_inject(inject, ctx, h["x"], h["y"])
        st, meta = residual_stamp(ctx, h["x"], h["y"], {k: v for k, v in inject.items() if k != "stack"} if inject else None)
        if st is None:
            print(h["key"], "skip", meta, flush=True)
            continue
        t1 = time.time()
        meta["v1"] = v1_score(ctx, h["x"], h["y"], inject, cuts, sig1)
        meta["v1_seconds"] = time.time() - t1
        for k in arrs:
            arrs[k].append(st[k])
        metas.append(dict(h, **meta, cell=cell))
        print(h["key"], "%.1fs" % meta["fit_seconds"], "v1 %.1f" % (meta["v1"].get("max_sn_int") or 0), flush=True)
    np.savez(outf, **{k: np.array(v) for k, v in arrs.items()})
    metaf.write_text(json.dumps(metas, default=float))
    del ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--cells", nargs="*")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    cuts = json.loads((EXP / "calibration" / "cuts.json").read_text())["cuts"]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for cell, spec in plan.items():
        if a.cells and cell not in a.cells:
            continue
        run_cell(cell, spec, a.out, a.cache, cuts, a.cache)


if __name__ == "__main__":
    main()
