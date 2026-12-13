"""Realistic injections for detector v3, built from the measured ECLIPSE lenses in the footprint.

What is measured, and used:
  * arc SED: the v2 joint fit of the grade-A lens L003345 (054m53x63y64, the only ECLIPSE A/B lens with a confirmed
    v2 fit and a measured per-band arc flux): per-band source amplitudes relative to F146 (ARC_SED_L003345 below,
    from v2work/known_v2.jsonl). Each injection perturbs it by a power-law tilt: delta mag(b) = -2.5 t log10(lambda_b
    / 1.46 um), t ~ N(0, 0.5) (spread UNVERIFIED: one measured arc cannot give a scatter);
  * theta_E (Ops, 11 Dec, research addition N8): a grid extended below 0.8", THETA_GRID = 0.3/0.5/0.65/0.8/1.2/1.8/
    2.5", for per-theta_E recall, PLUS real-like draws: log-normal, median 0.85", sigma_ln 0.4, truncated to 0.3-2.5"
    (ECLIPSE A, arXiv:2611.15883, typical 0.85" +0.44/-0.24, as quoted by the research additions file; not re-checked
    here, UNVERIFIED). L003345's own v2 fit is 0.60";
  * arc brightness: total lensed F146 AB uniform 21.5-25.0 (as v2; L003345's arc total from the fit is MAG_L003345);
  * host types: real hosts of the training cells in the TOP 25% of the v3 lens-host prior (the population v3 scans),
    at least 8" from any ECLIPSE object; lens q and PA from the host catalogue (as v2).
Rendering: inject_v2.render (4x ray-traced SIE + shear, exponential source + 0-3 clumps), flat f_nu then rescaled per
band to the SED; convolved with the empirical PSF of a DIFFERENT cell (inject_v2.PSF_PARTNER), as v2.
Injections go into the real coadds of the TRAINING cells only (054m53x60y62, 054m53x63y64).
"""
import numpy as np

import v3core as W         # noqa: F401  (path setup)
import inject_v2 as I
import v2core as V

TRAIN_CELLS = ("054m53x60y62", "054m53x63y64")
HELDOUT_CELLS = ("054m53x61y59", "054m53x61y61", "054m53x62y57", "054m53x63y58")
THETA_GRID = (0.3, 0.5, 0.65, 0.8, 1.2, 1.8, 2.5)
TE_REAL_MEDIAN, TE_REAL_SIGLN, TE_REAL_RANGE = 0.85, 0.4, (0.3, 2.5)


def draw_theta_real(rng):
    """Real-like theta_E: log-normal (median 0.85", sigma_ln 0.4) truncated to 0.3-2.5" by rejection."""
    while True:
        t = float(TE_REAL_MEDIAN * np.exp(TE_REAL_SIGLN * rng.normal()))
        if TE_REAL_RANGE[0] <= t <= TE_REAL_RANGE[1]:
            return t
MAG_RANGE = I.MAG_RANGE
# v2 joint-fit source amplitudes of L003345 (v2work/known_v2.jsonl, key EUCL-DR1-L003345:pos), MJy/sr pixel sums
_L003345 = {"f062": 7.383256527892251, "f106": 14.193817445365738, "f146": 16.672987809052998,
            "f158": 17.359310061248543, "f213": 22.342975703175508}
ARC_SED_L003345 = {b: v / _L003345["f146"] for b, v in _L003345.items()}
MAG_L003345 = float(V.C.lc.sum_to_mag(_L003345["f146"], V.PIX))
TILT_SD = 0.5


def draw(rng, theta_e, host_q, host_phi):
    p = I.draw_params(rng, theta_e, host_q, host_phi)
    p["c062_146"] = 0.0                       # flat render; the SED is applied per band below
    t = float(rng.normal(0, TILT_SD))
    p["sed_tilt"] = t
    p["sed"] = {b: ARC_SED_L003345[b] * 10 ** (0.4 * 2.5 * t * np.log10(I.LC_PIVOT[b] / 1.46)) for b in V.BANDS}
    return p


def injection_for_host(ctx, i, theta_e, rng, psfs):
    cat = ctx.cat
    host_q = 1.0 - float(cat["ellipticity"][i]) if np.isfinite(cat["ellipticity"][i]) else 0.8
    host_phi = np.radians(float(cat["orientation_pix"][i])) if np.isfinite(cat["orientation_pix"][i]) else 0.0
    p = draw(rng, theta_e, host_q, host_phi)
    x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
    c, cen = ctx.cell.cutout(ctx.cell.img["f146"], x, y, V.HALF)
    flat = I.render(c.shape, cen[0], cen[1], p, psfs, ctx.bands)
    stamps = {b: flat[b] * p["sed"][b] for b in ctx.bands}
    return stamps, p, (x, y)
