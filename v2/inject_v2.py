"""Realistic lens injections for detector v2, matched to the ECLIPSE grade-A/B lenses (see PREDECLARATION_v2.md).

ECLIPSE (Zenodo 19654904) carries no Einstein radius, so theta_E follows the Euclid Q1 strong-lens literature
(mostly 0.5-2.5"): injections are made on the fixed reporting grid 0.5/0.8/1.2/1.8/2.5" and summaries may be
weighted by the stated prior (UNVERIFIED recollection of the published distribution, see PREDECLARATION_v2.md).

Hosts: real massive red ellipticals in the cell (F146 kron AB 18.5-21, is_extended, F062-F146 core colour in the
red half of that set), at least 8" from any ECLIPSE object. Lens: SIE aligned with the host light (axis ratio
from the catalogue ellipticity) plus external shear. Source: elliptical exponential plus 0-3 compact clumps,
power-law SED anchored on the measured L003345 arc colour, total lensed F146 AB drawn uniform in 21.5-25.0.
Rendered by ray-tracing at 4x oversampling and convolved with the empirical PSF of a DIFFERENT cell (a realistic
PSF mismatch; the fitter uses the host cell's own PSF).
"""
import json
from pathlib import Path

import numpy as np
from scipy import fft as sfft

import v2core as V

LC_PIVOT = {"f062": 0.62, "f106": 1.06, "f146": 1.46, "f158": 1.58, "f213": 2.13}
THETA_GRID = [0.5, 0.8, 1.2, 1.8, 2.5]
MAG_RANGE = (21.5, 25.0)
HOST_MAG = (18.5, 21.0)
PSF_PARTNER = {"054m53x60y62": "054m53x63y64", "054m53x63y64": "054m53x60y62",
               "054m53x61y59": "054m53x61y61", "054m53x61y61": "054m53x61y59",
               "054m53x62y57": "054m53x63y58", "054m53x63y58": "054m53x62y57"}


def eclipse_positions():
    p = V.EXP / "inventory" / "eclipse-in-footprint.json"
    return [(float(r["RA_obj"]), float(r["DEC_obj"]), r["Unique_Identifier"], r["Expert_Grade"])
            for r in json.loads(p.read_text())]


def near_eclipse(ctx, idx, radius_as=8.0):
    """Boolean per catalogue row: within radius of any ECLIPSE object (all grades) in the footprint."""
    cat = ctx.cat
    out = np.zeros(len(idx), bool)
    for ra, dec, _, _ in eclipse_positions():
        x, y = ctx.cell.sky_to_pix(ra, dec)
        x, y = float(x), float(y)
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        d = np.hypot(cat["x_centroid"][idx] - x, cat["y_centroid"][idx] - y) * V.PIX
        out |= d < radius_as
    return out


def core_colour(ctx, i, r_as=0.5):
    cl = ctx.cell
    fl = {}
    for b in ("f062", "f146"):
        c, cen = cl.cutout(cl.img[b], ctx.cat["x_centroid"][i], ctx.cat["y_centroid"][i], 12)
        if c is None or not np.isfinite(c).all():
            return np.nan
        yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]]
        fl[b] = c[np.hypot(xx - cen[0], yy - cen[1]) * V.PIX <= r_as].sum()
    if fl["f062"] <= 0 or fl["f146"] <= 0:
        return np.nan
    return float(-2.5 * np.log10(fl["f062"] / fl["f146"]))


def edge_ok(ctx, i, pad=V.HALF + 5):
    x, y = ctx.cat["x_centroid"][i], ctx.cat["y_centroid"][i]
    ny, nx = ctx.cell.shape
    return pad < x < nx - pad and pad < y < ny - pad


def matched_hosts(ctx):
    """Indices of red massive-elliptical-like hosts (pre-stated selection) and their core colours."""
    cat = ctx.cat
    m = cat["kron_abmag"]
    ext = cat["is_extended"].astype(bool)
    idx = np.where(ext & np.isfinite(m) & (m >= HOST_MAG[0]) & (m <= HOST_MAG[1]))[0]
    idx = np.array([i for i in idx if edge_ok(ctx, i)])
    idx = idx[~near_eclipse(ctx, idx)]
    col = np.array([core_colour(ctx, i) for i in idx])
    good = np.isfinite(col)
    idx, col = idx[good], col[good]
    red = col >= np.median(col)
    return idx[red], col[red]


def all_hosts(ctx):
    """v1 host population (F146 kron 15-22, is_extended), edge- and ECLIPSE-excluded: the general false-alarm set."""
    idx = np.array([i for i in V.C.select_hosts(ctx.cat) if edge_ok(ctx, i)])
    return idx[~near_eclipse(ctx, idx)]


def partner_psf(ctx, cache_dir):
    other = PSF_PARTNER.get(ctx.name)
    p = Path(cache_dir) / ("ctx_%s.npz" % other) if other else None
    if p is not None and p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}, other
    return dict(ctx.psf), ctx.name + " (own PSF: partner cache missing)"


def draw_params(rng, theta_e, host_q, host_phi):
    p = {"theta_e": float(theta_e)}
    p["qm"] = float(np.clip(host_q + rng.normal(0, 0.1), 0.5, 0.98))
    p["phim"] = float(host_phi + np.radians(rng.normal(0, 10)))
    g, ga = rng.uniform(0, 0.05), rng.uniform(0, np.pi)
    p["g1"], p["g2"] = float(g * np.cos(2 * ga)), float(g * np.sin(2 * ga))
    b, tb = 0.6 * theta_e * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
    p["bx"], p["by"] = float(b * np.cos(tb)), float(b * np.sin(tb))
    p["re_src"] = float(np.exp(rng.uniform(np.log(0.05), np.log(0.25))))
    p["q_src"] = float(rng.uniform(0.4, 1.0))
    p["phi_src"] = float(rng.uniform(0, np.pi))
    ncl = int(rng.integers(0, 4))
    fcl = rng.uniform(0.1, 0.4) if ncl else 0.0
    p["clumps"] = [{"dx": float(rng.normal(0, p["re_src"])), "dy": float(rng.normal(0, p["re_src"])),
                    "sig": float(rng.uniform(0.015, 0.04)), "frac": float(fcl / ncl)} for _ in range(ncl)]
    p["mag_f146"] = float(rng.uniform(*MAG_RANGE))
    p["c062_146"] = float(np.clip(rng.normal(0.8, 0.4), -0.3, 2.0))
    return p


def render(shape, cx, cy, p, psfs, bands, os_=4):
    """Lensed, PSF-convolved images per band (MJy/sr per pixel), total F146 = mag_f146 AB."""
    ny, nx = shape
    g = (np.arange(ny * os_) + 0.5) / os_ - 0.5
    X = (g[None, :] - cx) * V.PIX
    Y = (g[:, None] - cy) * V.PIX
    X, Y = np.broadcast_to(X, (len(g), len(g))), np.broadcast_to(Y, (len(g), len(g)))
    ax, ay = V.LM.sie_alpha(X, Y, p["theta_e"], p["qm"], p["phim"])
    sx = X - ax - (p["g1"] * X + p["g2"] * Y)
    sy = Y - ay - (p["g2"] * X - p["g1"] * Y)
    r = V._ell_r(sx, sy, p["bx"], p["by"], p["q_src"], p["phi_src"])
    base = np.exp(-V.B_EXP * (r / p["re_src"] - 1.0))
    # normalise base and clumps by their intrinsic (source-plane) flux so clump fractions are source-plane fractions
    fb = 2 * np.pi * p["re_src"] ** 2 * p["q_src"] * np.exp(V.B_EXP) / V.B_EXP ** 2
    img = (1 - sum(c["frac"] for c in p["clumps"])) * base / fb
    for c in p["clumps"]:
        rr2 = (sx - p["bx"] - c["dx"]) ** 2 + (sy - p["by"] - c["dy"]) ** 2
        img = img + c["frac"] * np.exp(-0.5 * rr2 / c["sig"] ** 2) / (2 * np.pi * c["sig"] ** 2)
    img = img.reshape(ny, os_, nx, os_).mean(axis=(1, 3))
    alpha = p["c062_146"] / 0.93
    out = {}
    tot146 = V.C.lc.mag_to_mjysr_sum(p["mag_f146"], V.PIX)
    for b in bands:
        k = psfs[b]
        sh = tuple(sfft.next_fast_len(s + k.shape[0] - 1, real=True) for s in shape)
        conv = sfft.irfft2(sfft.rfft2(img, sh) * sfft.rfft2(k, sh), sh)
        o = k.shape[0] // 2
        conv = conv[o:o + ny, o:o + nx]
        mag_b = p["mag_f146"] - 2.5 * alpha * np.log10(LC_PIVOT[b] / 1.46)
        out[b] = conv
        out[b + "_target"] = V.C.lc.mag_to_mjysr_sum(mag_b, V.PIX)
    # normalise: F146 total in the stamp equals the drawn magnitude; other bands follow the SED
    s146 = out["f146"].sum()
    res = {}
    for b in bands:
        res[b] = (out[b] / max(out[b].sum(), 1e-30) * out[b + "_target"]).astype(np.float64)
    assert abs(res["f146"].sum() / tot146 - 1) < 1e-6 and s146 > 0
    return res


def injection_for_host(ctx, i, theta_e, rng, psfs):
    cat = ctx.cat
    host_q = 1.0 - float(cat["ellipticity"][i]) if np.isfinite(cat["ellipticity"][i]) else 0.8
    host_phi = np.radians(float(cat["orientation_pix"][i])) if np.isfinite(cat["orientation_pix"][i]) else 0.0
    p = draw_params(rng, theta_e, host_q, host_phi)
    x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
    c, cen = ctx.cell.cutout(ctx.cell.img["f146"], x, y, V.HALF)
    stamps = render(c.shape, cen[0], cen[1], p, psfs, ctx.bands)
    return stamps, p, (x, y)
