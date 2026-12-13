"""Sector-withheld (SLACS-style) host subtraction: each angular sector is PREDICTED from a host fit that excludes its
own pixels plus a guard band, so an arc in that sector cannot help determine the host model that is subtracted.

Sources: <ARCHIVE>/02_projects/orb-ai-rnd/roman-telescope/record-20261209/research/
         roman-published-methods/METHODS.md ("A local test of foreground subtraction") and transfer_check.py;
         technique inventory #24 and lesson 2 (<ARCHIVE>/02_projects/astro-imaging/
         roman-fullfield-lens-search-20261211/TECHNIQUE_INVENTORY_FROM_CODEX_2026-12-07_10.md).
Their test (HST, fixed radial spline + quadrupole, 45-degree sectors, 12-degree guard): median injected light kept
74.2% -> 97.2% (smooth arcs), 80.4% -> 97.7% (clumpy), 90.2% -> 100% (compact impostors); residual RMS on untouched
hosts 1.119 -> 1.135; it did NOT raise real recovery (1/41 SLACS).

Implementation (numpy + scipy; mirrors lenscore.host_model's ring machinery so the two are directly comparable):
  per ring of width dr_px, per sector s (n_sectors equal sectors), fit azimuthal harmonics m = 0..mmax on the ring
  pixels whose azimuth is outside sector s widened by guard_deg on each side, with v1's one-sided clipping
  (+2.5 / -4 sigma); coefficients smoothed over 3 rings (as v1); the model in sector s is that fit evaluated there.
Default mmax = 2 (their quadrupole). Higher orders extrapolate badly into a withheld gap: with 8 sectors and a 12-degree
guard the withheld arc is 69 degrees, wider than half a period of any m >= 3 term.
"""
import numpy as np
from scipy import ndimage


def _design(t, mmax):
    """Even harmonics only (m = 0, 2, ..., mmax), as lenscore.host_model (which uses m = 0, 2, 4, 6, 8)."""
    cols = [np.ones_like(t)]
    for m in range(2, mmax + 1, 2):
        cols += [np.cos(m * t), np.sin(m * t)]
    return np.stack(cols, 1)


def sector_host_model(img, mask, cx, cy, rmax_px, n_sectors=8, guard_deg=12.0, mmax=2, dr_px=1.0, min_pix=8):
    """Returns model, residual, info. mask: pixels usable for fitting (True = use)."""
    img = np.asarray(img, float)
    ny, nx = img.shape
    y, x = np.mgrid[0:ny, 0:nx]
    dx, dy = x - cx, y - cy
    R = np.hypot(dx, dy)
    TH = np.arctan2(dy, dx)
    nr = int(rmax_px / dr_px) + 1
    k = np.minimum((R / dr_px).astype(int), nr)
    width = 2 * np.pi / n_sectors
    sec = np.floor(((TH + np.pi) % (2 * np.pi)) / width).astype(int) % n_sectors
    centres = -np.pi + (np.arange(n_sectors) + 0.5) * width
    half = 0.5 * width + np.radians(guard_deg)
    ncol = _design(np.zeros(1), mmax).shape[1]
    coef = np.full((n_sectors, nr, ncol), np.nan)
    for i in range(nr):
        ring = (k == i) & mask
        if ring.sum() < min_pix:
            continue
        v_all, t_all = img[ring], TH[ring]
        for s in range(n_sectors):
            dang = np.abs(np.angle(np.exp(1j * (t_all - centres[s]))))
            use = dang > half
            if use.sum() < min_pix:
                continue
            v, t = v_all[use], t_all[use]
            A = _design(t, mmax)
            if i < 2 or use.sum() < 3 * ncol + 3:
                A = A[:, :1]
            keep = np.ones(v.size, bool)
            c = None
            for _ in range(5):
                if keep.sum() < A.shape[1] + 3:
                    break
                c, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
                res = v - A @ c
                sd = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-12
                new = (res < 2.5 * sd) & (res > -4 * sd)
                if (new == keep).all():
                    break
                keep = new
            if c is not None:
                coef[s, i, :] = 0.0
                coef[s, i, :len(c)] = c
    model = np.zeros_like(img)
    idx = np.arange(nr)
    rr = np.clip(R / dr_px - 0.5, 0, nr - 1)
    ok_all = True
    for s in range(n_sectors):
        cs = coef[s]
        good = np.isfinite(cs[:, 0])
        if good.sum() < 3:
            ok_all = False
            continue
        for j in range(ncol):
            cs[:, j] = np.interp(idx, idx[good], cs[good, j])
            if nr > 4:
                cs[2:, j] = ndimage.uniform_filter1d(cs[2:, j], 3, mode="nearest")
        sel = sec == s
        t = TH[sel]
        A = _design(t, mmax)
        cj = np.stack([np.interp(rr[sel], idx, cs[:, j]) for j in range(ncol)], 1)
        model[sel] = (A * cj).sum(1)
        model[sel & (R > rmax_px)] = cs[-1, 0]
    return model, img - model, dict(n_sectors=n_sectors, guard_deg=guard_deg, mmax=mmax, complete=ok_all)


def retention(res_injected, res_base, injected, region):
    """Fraction of injected light kept in `region` after host subtraction: (res_inj - res_base) / injected."""
    tot = float(injected[region].sum())
    return float((res_injected[region] - res_base[region]).sum() / tot) if tot > 0 else float("nan")
