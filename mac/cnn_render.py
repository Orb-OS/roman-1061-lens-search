"""Stamp renderer for the Roman lens-finding CNN (instructed by Ops). Pinned by sha256 in mac/roman_cnn_train_job.sh
and imported by its training stage on the Apple M2 Max Mac; the Windows laptop builder (mac/cnn_simset.py) imports the same file, so the code
that renders on the Apple M2 Max Mac is byte-identical to the code tested on the Windows laptop.

Imports numpy, scipy (fft, ndimage, special) and lenscore (pinned in the job at the lead-job commit) only. No file
access, no randomness: every stamp is a pure function of the pinned inputs (a host cutout, a row of drawn source
parameters, an empirical PSF set), so any stamp can be re-rendered anywhere from the same inputs.

Version 2 (lead, 11 Dec: render speed): the v1 host model is re-implemented here vectorised over all rings and all
5 bands at once (host_residuals), the same per-ring robust harmonic fit as lenscore.host_model but solved by batched
normal equations instead of one lstsq per ring; and the arc's source image is transformed once for all 5 PSFs. The
results agree with v1 to rounding (see the tolerance in mac/CNN_TRAIN_NOTES.md), not bit for bit.

A stamp is 128 x 128 px (7.04") x 10 channels: the 5 raw bands (f062, f106, f146, f158, f213; MJy/sr, non-finite -> 0)
then the same bands minus the v1 host model (lenscore.host_model, rmax 4"). Positives get the lensed arc added to the
raw bands FIRST; the host model is fitted after, so the subtracted channels carry real subtraction errors.
Lens: SIE (Keeton 2001 form, as review_records/phys/lensmodel.sie_alpha) + external shear; source: elliptical Sersic
(index n) plus up to 3 Gaussian clumps, 4x oversampled, convolved per band with the empirical PSF, flat in f_nu with
total F146 = mag_f146 AB, then scaled per band by the SED factors (as inject_v3.draw with inject_v2.render).
"""
import hashlib

import numpy as np
from scipy import fft as sfft
from scipy import ndimage
from scipy import sparse
from scipy.special import gamma

import lenscore as lc

VERSION = "cnn-render-2"
STAMP = 128
HALF = STAMP // 2
CHANNELS = 10
BANDS = ("f062", "f106", "f146", "f158", "f213")
PIX = 0.0549835                     # arcsec / px
RMAX_PX = 4.0 / PIX                 # v1 host-model radius
SHIFT_PX = 5                        # host cutouts are STAMP + 2 * SHIFT_PX wide; a stamp is a crop at (dx, dy)
HOST = STAMP + 2 * SHIFT_PX
OS = 4                              # oversampling of the lensed source
MAX_CLUMPS = 3
PAR = ("theta_e", "qm", "phim", "g1", "g2", "bx", "by", "re_src", "q_src", "phi_src", "n_src", "mag_f146",
       "sed_f062", "sed_f106", "sed_f146", "sed_f158", "sed_f213", "sed_tilt")
CLUMP = ("dx", "dy", "sig", "frac")
MIN_VALID = 0.9


def sie_alpha(x, y, theta_e, q, phi):
    """Deflection of an SIE with kappa = theta_e / (2 sqrt(q x'^2 + y'^2 / q)), major axis at position angle phi."""
    q = type(q)(min(max(q, 1e-3), 0.9999))
    c, s = np.cos(phi), np.sin(phi)
    xp = c * x + s * y
    yp = -s * x + c * y
    b = theta_e * np.sqrt(q)
    psi = np.sqrt(q * q * xp * xp + yp * yp) + type(q)(1e-12)
    f = np.sqrt(1 - q * q)
    axp = b / f * np.arctan(f * xp / psi)
    ayp = b / f * np.arctanh(np.clip(f * yp / psi, type(q)(-0.999999), type(q)(0.999999)))
    return c * axp - s * ayp, s * axp + c * ayp


def sersic_bn(n):
    return 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n * n)


def ell_r(X, Y, x0, y0, q, phi):
    c, s = np.cos(phi), np.sin(phi)
    u = (X - x0) * c + (Y - y0) * s
    v = (-(X - x0) * s + (Y - y0) * c) / q
    return np.sqrt(u * u + v * v)


def arc(par, clumps, cx, cy, psfs):
    """(5, STAMP, STAMP) float64 lensed arc in MJy/sr. par: PAR vector; clumps: (MAX_CLUMPS, 4) rows, frac 0 = none;
    psfs: (5, k, k) empirical PSFs; (cx, cy): the lens centre in stamp pixels."""
    p = dict(zip(PAR, (float(v) for v in par)))
    f4 = np.float32
    g = ((np.arange(STAMP * OS) + 0.5) / OS - 0.5)
    X = np.ascontiguousarray(np.broadcast_to(((g[None, :] - cx) * PIX).astype(f4), (len(g), len(g))))
    Y = np.ascontiguousarray(np.broadcast_to(((g[:, None] - cy) * PIX).astype(f4), (len(g), len(g))))
    ax, ay = sie_alpha(X, Y, f4(p["theta_e"]), f4(p["qm"]), f4(p["phim"]))
    g1, g2 = f4(p["g1"]), f4(p["g2"])
    sx = X - ax - (g1 * X + g2 * Y)
    sy = Y - ay - (g2 * X - g1 * Y)
    n = p["n_src"]
    bn = sersic_bn(n)
    r = ell_r(sx, sy, f4(p["bx"]), f4(p["by"]), f4(p["q_src"]), f4(p["phi_src"]))
    base = np.exp(f4(-bn) * ((r * f4(1 / p["re_src"])) ** f4(1.0 / n) - f4(1.0)))
    fb = 2 * np.pi * n * p["re_src"] ** 2 * p["q_src"] * np.exp(bn) * bn ** (-2 * n) * gamma(2 * n)
    used = [c for c in np.asarray(clumps, float) if c[3] > 0]
    img = f4((1 - sum(c[3] for c in used)) / fb) * base
    for dx, dy, sig, frac in used:
        rr2 = (sx - f4(p["bx"] + dx)) ** 2 + (sy - f4(p["by"] + dy)) ** 2
        img += f4(frac / (2 * np.pi * sig ** 2)) * np.exp(rr2 * f4(-0.5 / sig ** 2))
    img = img.astype(np.float64).reshape(STAMP, OS, STAMP, OS).mean(axis=(1, 3))
    tot = lc.mag_to_mjysr_sum(p["mag_f146"], PIX)
    ker = np.asarray(psfs, float)
    sh = tuple(sfft.next_fast_len(s + ker.shape[-1] - 1, real=True) for s in (STAMP, STAMP))
    conv = sfft.irfft2(sfft.rfft2(img, sh)[None] * sfft.rfft2(ker, sh, axes=(-2, -1)), sh, axes=(-2, -1))
    o = ker.shape[-1] // 2
    conv = conv[:, o:o + STAMP, o:o + STAMP]
    sed = np.array([p["sed_" + b] for b in BANDS])
    return conv / np.maximum(conv.sum(axis=(1, 2)), 1e-30)[:, None, None] * (tot * sed)[:, None, None]


# ----------------------------------------------------------------------------- the v1 host model, vectorised
NR = int(RMAX_PX) + 1                 # rings of 1 px, as lenscore.host_model(rmax_px=RMAX_PX, dr_px=1)
NH = 9                                # harmonics m = 0, 2, 4, 6, 8 (cos and sin)
IU = np.triu_indices(NH)
_GEOM = {}


def ring_geometry(cx, cy):
    """Per-stamp ring layout: P (NR, maxp) flat pixel indices per ring (padding -> STAMP*STAMP, a dummy pixel), the
    design matrix A (NR, maxp, NH), and the pixel-level radius and harmonic terms for evaluating the model."""
    key = (float(cx), float(cy))
    if key in _GEOM:
        return _GEOM[key]
    y, x = np.mgrid[0:STAMP, 0:STAMP]
    dx, dy = x - cx, y - cy
    R = np.hypot(dx, dy)
    k = np.minimum(R.astype(int), NR).ravel()
    order = np.argsort(k, kind="stable")
    counts = np.bincount(k, minlength=NR + 1)[:NR]
    maxp = int(counts.max())
    P = np.full((NR, maxp), STAMP * STAMP, np.int64)
    start = 0
    for i in range(NR):
        P[i, :counts[i]] = order[start:start + counts[i]]
        start += counts[i]
    Rs = np.where(R > 0, R, 1.0)
    c1, s1 = np.where(R > 0, dx / Rs, 1.0), np.where(R > 0, dy / Rs, 0.0)   # cos, sin of arctan2(dy, dx)
    c2, s2 = c1 * c1 - s1 * s1, 2 * c1 * s1
    hs = [np.ones_like(R), c2, s2]
    for _ in range(3):                                   # m = 4, 6, 8 by angle addition
        cp, sp = hs[-2], hs[-1]
        hs += [cp * c2 - sp * s2, sp * c2 + cp * s2]
    harm = np.stack(hs).reshape(NH, -1)                  # 1, cos 2t, sin 2t, ..., cos 8t, sin 8t
    A = np.ascontiguousarray(np.append(harm, np.zeros((NH, 1)), 1)[:, P].transpose(1, 2, 0))   # (NR, maxp, NH)
    At = np.ascontiguousarray(np.swapaxes(A, 1, 2))     # (NR, NH, maxp)
    Gfull = At @ A                                       # per ring, sum over all its pixels of a a^T
    # the model at every pixel as one sparse map from the (NR, NH) ring coefficients: linear in radius between rings
    # (as np.interp), times the pixel's harmonic terms; outside RMAX_PX the last ring's mean
    rr = np.clip(R - 0.5, 0, NR - 1).ravel()
    i0 = np.minimum(rr.astype(int), NR - 2)
    w = (rr - i0)[:, None]
    cols = i0[:, None] * NH + np.arange(NH)
    ind = np.concatenate([cols, cols + NH], 1)
    val = np.concatenate([harm.T * (1 - w), harm.T * w], 1)
    outer = (R > RMAX_PX).ravel()
    ind[outer] = (NR - 1) * NH
    val[outer] = 0.0
    val[outer, 0] = 1.0
    npix = STAMP * STAMP
    Hs = sparse.csr_matrix((val.ravel(), ind.ravel(), np.arange(0, 2 * NH * npix + 1, 2 * NH)), shape=(npix, NR * NH))
    g = dict(P=P, A=A, At=At, Gfull=Gfull, real=P < STAMP * STAMP, Hs=Hs)
    if len(_GEOM) > 256:
        _GEOM.clear()
    _GEOM[key] = g
    return g


def masked_median(X, K):
    """Median along the last axis of X over the entries where K, as np.median (mean of the two middle values)."""
    n = K.sum(-1)
    Y = np.sort(np.where(K, X, np.inf), axis=-1)
    lo = np.maximum((n - 1) // 2, 0)[..., None]
    hi = np.maximum(n // 2, 0)[..., None]
    return 0.5 * (np.take_along_axis(Y, lo, -1)[..., 0] + np.take_along_axis(Y, hi, -1)[..., 0])


def scatter_add(T, r_, b_, vals):
    """T[r_, b_] += vals, summing repeated (r_, b_) pairs (np.add.at, by sorting and np.add.reduceat)."""
    nb = T.shape[1]
    flat = r_ * nb + b_
    o = np.argsort(flat, kind="stable")
    f = flat[o]
    starts = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    sums = np.add.reduceat(vals[o].reshape(len(o), -1), starts, axis=0)
    T.reshape(T.shape[0] * nb, -1)[f[starts]] += sums


def host_residuals(imgs, masks, cx, cy):
    """lenscore.host_model(img, mask, cx, cy, RMAX_PX) for a stack of bands sharing one centre, vectorised: per ring
    of 1 px a fit of m = 0, 2, 4, 6, 8 harmonics (1 term inside 2 px, 5 terms under 40 pixels), up to 5 rounds of
    clipping at +2.5 / -4 sigma (1.4826 MAD), rings with under 8 pixels skipped, coefficients interpolated over
    skipped rings and smoothed over 3 rings beyond ring 2, the outer region set to the last ring's mean.
    imgs, masks: (B, STAMP, STAMP). Returns the residuals img - model, (B, STAMP, STAMP) float64."""
    g = ring_geometry(cx, cy)
    P, A, At = g["P"], g["A"], g["At"]
    B = len(imgs)
    flat = np.concatenate([imgs.reshape(B, -1), np.zeros((B, 1))], 1)
    mflat = np.concatenate([masks.reshape(B, -1), np.zeros((B, 1), bool)], 1)
    V = np.ascontiguousarray(np.swapaxes(flat[:, P], 0, 1))  # ring-major: (NR, B, maxp)
    M = np.ascontiguousarray(np.swapaxes(mflat[:, P], 0, 1))
    nsel = M.sum(-1)                                     # (NR, B)
    ring = np.arange(NR)
    ncol = np.where(ring[:, None] < 2, 1, np.where(nsel < 40, 5, NH))
    cols = np.arange(NH)[None, None] < ncol[..., None]   # (NR, B, NH)
    eye = np.eye(NH, dtype=bool)
    # the normal equations of the kept pixels, kept up to date as pixels leave or rejoin the fit
    G = np.repeat(g["Gfull"][:, None], B, 1)
    r_, b_, p_ = np.nonzero(g["real"][:, None, :] & ~M)  # invalid pixels: never in any fit
    if len(r_):
        a_ = A[r_, p_]
        scatter_add(G, r_, b_, -a_[:, :, None] * a_[:, None, :])
    rhs = (V * M) @ A                                    # (NR, B, NH)
    keep = M.copy()
    active = nsel >= 8
    coef = np.zeros((NR, B, NH))
    fitted = np.zeros((NR, B), bool)
    for it in range(5):
        active &= ~(keep.sum(-1) < ncol + 3)
        ri, bi = np.nonzero(active)                      # the (ring, band) fits still running
        if not len(ri):
            break
        cw = cols[ri, bi]
        Gs = np.where(cw[:, :, None] & cw[:, None, :], G[ri, bi], 0.0) + (~cw[:, :, None] & eye)
        c = np.linalg.solve(Gs, np.where(cw, rhs[ri, bi], 0.0)[..., None])[..., 0]
        coef[ri, bi] = c
        fitted[ri, bi] = True
        ra, inv = np.unique(ri, return_inverse=True)       # only the rings with a fit still running
        cfull = np.zeros((len(ra), B, NH))
        cfull[inv, bi] = c
        res = (V[ra] - cfull @ At[ra])[inv, bi]
        Kr, Mr = keep[ri, bi], M[ri, bi]
        m = masked_median(res, Kr)
        s = 1.4826 * masked_median(np.abs(res - m[:, None]), Kr) + 1e-12
        new = (res < 2.5 * s[:, None]) & (res > -4 * s[:, None]) & Mr
        same = (new == Kr).all(-1)
        n_, p_ = np.nonzero(new != Kr)
        if len(n_):
            r_, b_ = ri[n_], bi[n_]
            sign = np.where(new[n_, p_], 1.0, -1.0)
            a_ = A[r_, p_]
            scatter_add(G, r_, b_, sign[:, None, None] * a_[:, :, None] * a_[:, None, :])
            scatter_add(rhs, r_, b_, (sign * V[r_, b_, p_])[:, None] * a_)
            keep[r_, b_, p_] = new[n_, p_]
        active[ri[same], bi[same]] = False
    coef, fitted = np.swapaxes(coef, 0, 1), fitted.T     # (B, NR, NH), (B, NR)
    out = imgs.reshape(B, -1).copy()
    cf = np.zeros((B, NR, NH))
    use = fitted.sum(1) >= 3                             # bands with under 3 fitted rings get no model (v1)
    for b in np.flatnonzero(use):
        good = fitted[b]
        cf[b] = coef[b]
        for j in range(NH):
            cf[b, :, j] = np.interp(ring, ring[good], coef[b, good, j])
        cf[b, 2:] = ndimage.uniform_filter1d(cf[b, 2:], 3, axis=0, mode="nearest")
    model = (g["Hs"] @ cf.reshape(B, NR * NH).T).T
    out[use] -= model[use]
    return out.reshape(B, STAMP, STAMP)


def channels(raw, cx, cy):
    """(5, 128, 128) raw bands -> (10, 128, 128) float32: raw (non-finite -> 0), then raw minus the v1 host model."""
    a = np.asarray(raw, np.float64)
    valid = np.isfinite(a)
    img = np.where(valid, a, 0.0)
    res = host_residuals(img, valid, cx, cy)
    out = np.empty((CHANNELS, STAMP, STAMP), np.float32)
    out[:5] = img
    out[5:] = np.where(valid, res, 0.0)
    return out


def crop(host, dx, dy):
    """The 128-px stamp of a (5, HOST, HOST) host cutout whose centre pixel is the host's rounded centroid, shifted
    so the host sits at about (HALF - dx, HALF - dy)."""
    ox, oy = SHIFT_PX + int(dx), SHIFT_PX + int(dy)
    return np.asarray(host[:, oy:oy + STAMP, ox:ox + STAMP], np.float64)


def valid_fraction(raw):
    return float(np.isfinite(raw).mean())


def sim_stamp(host, fx, fy, dx, dy, lens, par, clumps, psfs):
    """One simulated stamp: the host crop, plus the arc when lens, then channels(). (fx, fy): the host centroid's
    offset from its rounded pixel. Returns (10, 128, 128) float32."""
    raw = crop(host, dx, dy)
    cx, cy = HALF - int(dx) + float(fx), HALF - int(dy) + float(fy)
    if valid_fraction(raw) < MIN_VALID:
        raise ValueError("stamp below the valid-pixel floor")
    if lens:
        raw = raw + arc(par, clumps, cx, cy, psfs)
    return channels(raw, cx, cy)


def real_stamp(raw, cx, cy):
    """A real (unsimulated) 128-px cutout -> channels."""
    return channels(np.asarray(raw, np.float64), float(cx), float(cy))


def x_sha256(x):
    """sha256 of an array's C-order bytes (the digest recorded for every rendered shard)."""
    return hashlib.sha256(np.asarray(x, order="C").tobytes()).hexdigest()
