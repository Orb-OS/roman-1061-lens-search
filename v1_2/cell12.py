"""Detector v1.2: v1's process_host (cell.py, imported and never edited) with ONE change: the host model is the
sector-withheld (SLACS-style) fit from v3/ports/sector_host.py instead of lenscore.host_model's per-ring harmonic
fit (m = 0..8). Everything else (cutout, S/N smoothing, arc finder, geometry pre-cut, per-band forced measurement,
counter-image S/N) is identical; the body below is cell.process_host with the two host_model calls swapped.

Sector-host settings, fixed before any measurement (their published-methods values): 8 sectors of 45 degrees,
12-degree guard, even harmonics m = 0, 2 (their quadrupole), rings of 1 px, v1's clipping and 3-ring smoothing.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "v3" / "ports"))
import cell as C            # noqa: E402  (read-only)
import criteria             # noqa: E402
import lenscore as lc       # noqa: E402
import sector_host as SH    # noqa: E402

VERSION = "v1.2"
SECTOR = dict(n_sectors=8, guard_deg=12.0, mmax=2)


def host_model12(img, mask, cx, cy, rmax_px):
    model, res, _ = SH.sector_host_model(img, mask, cx, cy, rmax_px, **SECTOR)
    return model, res


def process_host(cell, x, y, psf_sigma_px, inject=None, bands_for_colour=C.BANDS, geom_only=True, return_res=False):
    """cell.process_host with the sector-withheld host model. return_res adds the stack model/residual (diagnostic)."""
    half = int(round(C.HALF_AS / cell.pix))
    cut, cen = cell.cutout(cell.stack, x, y, half)
    if cut is None:
        return {"status": "edge_or_gap"}
    cx, cy = cen
    valid = np.isfinite(cut)
    if valid.mean() < 0.9:
        return {"status": "edge_or_gap"}
    if inject is not None:
        cut = cut + inject["stack"]
    cut = np.where(valid, cut, 0.0)
    model, res = host_model12(cut, valid, cx, cy, C.RMAX_MODEL_AS / cell.pix)
    q, pa = lc.moments(model, valid, cx, cy, min(C.RMAX_MODEL_AS / cell.pix, 20))   # reporting summary, as v1
    snr, mad = C.smoothed_snr(res, valid, psf_sigma_px["stack"], (cx, cy), 0.3 / cell.pix)
    if snr is None:
        return {"status": "no_noise_region"}
    arcs_all = lc.find_arcs(snr, valid, cx, cy, cell.pix)
    arcs = [a for a in arcs_all if criteria.passes_geom(a)] if geom_only else arcs_all
    if arcs:
        lab, _ = ndimage.label(np.where(valid, snr, 0) > 2.0)
        for b in bands_for_colour:
            if b not in cell.img:
                continue
            cb, _ = cell.cutout(cell.img[b], x, y, half)
            vb = np.isfinite(cb)
            if inject is not None and b in inject:
                cb = cb + inject[b]
            cb = np.where(vb, cb, 0.0)
            _, rb = host_model12(cb, vb, cx, cy, C.RMAX_MODEL_AS / cell.pix)
            snb, madb = C.smoothed_snr(rb, vb, psf_sigma_px.get(b, psf_sigma_px["stack"]), (cx, cy), 0.3 / cell.pix)
            for a in arcs:
                m = (lab == a["label"]) & vb
                if snb is None or m.sum() == 0:
                    a["sn_" + b] = None
                    a["flux_" + b] = None
                    continue
                a["sn_" + b] = float(snb[m].mean() * np.sqrt(m.sum() / max(1.0, 2 * np.pi * psf_sigma_px["stack"] ** 2)))
                a["flux_" + b] = float(rb[m].sum())
        for a in arcs:
            a["counter_sn"] = lc.counter_image(snr, valid, cx, cy, cell.pix, a)
    out = {"status": "ok", "q": q, "pa": pa, "noise_mad": mad, "arcs": arcs, "centre": (cx, cy),
           "n_segments": len(arcs_all), "all_mid": [(a["mid_dx"], a["mid_dy"], a["sn_int"]) for a in arcs_all]}
    if return_res:
        out["_res"] = res
    return out
