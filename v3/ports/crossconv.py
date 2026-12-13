"""Full 2D PSF cross-convolution before any colour measurement (port of the counterimage lane's colour method).

Source: <ARCHIVE>/02_projects/orb-ai-rnd/roman-telescope/record-20261209/research/
        roman-counterimage-20261208/control/colour/colour.py (functions `match`, `positive`, `metrics`) and REPORT.md.
Their method: blur each band with the OTHER band's empirical 2D stellar kernel (wings to 0.60"), so both images carry
PSF_A (*) PSF_B exactly; no deconvolution, no Gaussian.  Coverage is propagated by convolving the validity mask with the
same kernel and keeping pixels with >= 99.5% kernel support (their `cover > .995`).

API (numpy + scipy only, no state):
    conv_same(img, ker)                         'same'-size linear FFT convolution, odd centred kernel
    positive_unit(k)                            clip negatives, normalise to unit sum (their `positive`)
    cross_convolve(a, b, psf_a, psf_b, valid_a=None, valid_b=None, min_cover=0.995)
        -> (a', b', valid)   a' = a (*) psf_b, b' = b (*) psf_a, renormalised by coverage; valid = both covered
    matched_kernel(psf_a, psf_b)               the common effective PSF (psf_a (*) psf_b), 'full' size
    ee_fractions(k, pix, radii, rnorm)         encircled-light fractions (diagnostic; their `metrics`)
    match_check(stars_a, stars_b, psf_a, psf_b, pix)
        held-out-star test of the match: each held-out star stamp of band A convolved with psf_b and of band B with
        psf_a; returns EE(0.20")/EE(0.60") for both stacks and their difference (theirs: 0.0013, 0.0010).

Units: the caller must pass both bands on the SAME pixel grid (Roman L3 skycell coadds share one grid per skycell;
cell.same_grid enforces it) and in the same flux units (MJy/sr for L3).  Registration is NOT done here.
"""
import numpy as np
from scipy import fft as sfft


def conv_same(img, ker):
    img = np.asarray(img, float)
    ker = np.asarray(ker, float)
    if ker.shape[0] % 2 == 0 or ker.shape[1] % 2 == 0:
        raise ValueError("kernel must have odd dimensions (centred)")
    sh = tuple(sfft.next_fast_len(s + k - 1, real=True) for s, k in zip(img.shape, ker.shape))
    out = sfft.irfft2(sfft.rfft2(img, sh) * sfft.rfft2(ker, sh), sh)
    o0, o1 = ker.shape[0] // 2, ker.shape[1] // 2
    return out[o0:o0 + img.shape[0], o1:o1 + img.shape[1]]


def positive_unit(k):
    k = np.maximum(np.asarray(k, float), 0.0)
    s = k.sum()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("kernel has no positive flux")
    return k / s


def _one(img, valid, ker, min_cover):
    if valid is None:
        valid = np.isfinite(img)
    valid = np.asarray(valid, bool) & np.isfinite(img)
    cover = conv_same(valid.astype(float), ker)
    out = conv_same(np.where(valid, img, 0.0), ker) / np.maximum(cover, 1e-8)
    return out, cover >= min_cover


def cross_convolve(a, b, psf_a, psf_b, valid_a=None, valid_b=None, min_cover=0.995):
    """a (*) psf_b and b (*) psf_a on a shared grid; both outputs then have the effective PSF psf_a (*) psf_b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("bands must share one pixel grid")
    ka, kb = positive_unit(psf_a), positive_unit(psf_b)
    a2, va = _one(a, valid_a, kb, min_cover)
    b2, vb = _one(b, valid_b, ka, min_cover)
    return a2, b2, va & vb


def matched_kernel(psf_a, psf_b):
    ka, kb = positive_unit(psf_a), positive_unit(psf_b)
    sh = (ka.shape[0] + kb.shape[0] - 1, ka.shape[1] + kb.shape[1] - 1)
    return positive_unit(np.fft.irfft2(np.fft.rfft2(ka, sh) * np.fft.rfft2(kb, sh), sh))


def ee_fractions(k, pix, radii=(0.10, 0.20, 0.35), rnorm=0.60):
    k = np.asarray(k, float)
    h0, h1 = k.shape[0] // 2, k.shape[1] // 2
    yy, xx = np.mgrid[-h0:k.shape[0] - h0, -h1:k.shape[1] - h1]
    r = np.hypot(xx, yy) * pix
    tot = k[r <= rnorm + 1e-9].sum()
    return [float(k[r <= a + 1e-9].sum() / tot) for a in radii]


def match_check(stars_a, stars_b, psf_a, psf_b, pix, radius=0.20, rnorm=0.60):
    """Held-out stars (not used to build psf_a / psf_b): stack A (*) psf_b vs stack B (*) psf_a."""
    if not len(stars_a) or not len(stars_b):
        return None
    sa = np.median([s / s.sum() for s in stars_a], 0)
    sb = np.median([s / s.sum() for s in stars_b], 0)
    ma = conv_same(sa, positive_unit(psf_b))
    mb = conv_same(sb, positive_unit(psf_a))
    ea = ee_fractions(ma, pix, (radius,), rnorm)[0]
    eb = ee_fractions(mb, pix, (radius,), rnorm)[0]
    return dict(ee_a_matched=ea, ee_b_matched=eb, diff=ea - eb, radius_as=radius, rnorm_as=rnorm)
