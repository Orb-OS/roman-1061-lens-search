"""Image-parity (handedness) test with a mandatory resolvability/power gate (port of the counterimage lane's tests).

Sources: <ARCHIVE>/02_projects/orb-ai-rnd/roman-telescope/record-20261209/research/
         roman-counterimage-20261208/parity/REPORT.md, parity.py (F146) and f158-parity/REPORT.md, run.py (F158).
Their method: reconstruct the source from the OUTER image only, forecast the inner image through the lens model
(direct), build a rival that reflects the intrinsic forecast about its principal axis (mirror: same flux, centroid and
size) and a moment-matched smooth blob; score the data with the inverse-error-weighted direct-minus-mirror pattern
after projecting out a 7-column nuisance basis (constant, two gradients, template amplitude, two translations,
common scale); calibrate the score on injected direct / mirror / smooth / blank templates in off-source blocks
(calibration and evaluation blocks disjoint); require >= 80% recovery of correct-handedness injections.
Their findings for EUCL-DR1-L011565: F146 recovered 9/47 (19%); F158 34/80 (42.5%), both below the 80% criterion;
direct and mirror forecasts correlated 0.9944; foreground (host) mismatch at the target exceeded the parity effect
(0/80 under the most adverse foreground). Parity was NOT established at Roman resolution for that system.

What this port does (numpy + scipy only):
  forecast_from_arc   source from the arc pixels only (back-projected through a deflection function, deposited with
                      Gaussian kernels, surface brightness conserved), forward-traced into the counter-image mask,
                      convolved with an (empirical) PSF                                              -> direct
  mirror_template     reflection of the intrinsic (pre-PSF) forecast about its principal axis through its centroid
  smooth_template     Gaussian with the same flux, centroid and second moments
  parity_score        nuisance-projected direct-minus-mirror score (positive favours direct)
  injection_power     off-source block calibration: threshold from calibration blocks, recovery and false
                      identifications on disjoint evaluation blocks
  parity_test         the full test; result is UNRESOLVABLE unless corr(direct, mirror) < CORR_MAX and the correct-
                      handedness recovery >= RECOVERY_MIN (their 80%); only then DIRECT_FAVOURED / MIRROR_FAVOURED.
Applicability to our data: our possibles have unresolved or barely resolved arcs (theta_E ~0.5-2.4") at FWHM
0.22-0.32"; their result predicts UNRESOLVABLE in nearly all cases, so the gate is the load-bearing part.
"""
import numpy as np
from scipy import ndimage

CORR_MAX = 0.98          # direct-vs-mirror correlation above which handedness cannot be distinguished (theirs: 0.9944)
RECOVERY_MIN = 0.80      # their frozen power criterion


def _conv(img, psf):
    if psf is None:
        return img
    psf = np.asarray(psf, float)
    if np.ndim(psf) == 0:
        return ndimage.gaussian_filter(img, float(psf))
    sh = tuple(s + k - 1 for s, k in zip(img.shape, psf.shape))
    out = np.fft.irfft2(np.fft.rfft2(img, sh) * np.fft.rfft2(psf / psf.sum(), sh), sh)
    o0, o1 = psf.shape[0] // 2, psf.shape[1] // 2
    return out[o0:o0 + img.shape[0], o1:o1 + img.shape[1]]


def moments(img, mask=None):
    w = np.clip(np.asarray(img, float), 0, None)
    if mask is not None:
        w = w * mask
    s = w.sum()
    if s <= 0:
        raise ValueError("template has no positive flux")
    yy, xx = np.mgrid[0:w.shape[0], 0:w.shape[1]]
    mx, my = (w * xx).sum() / s, (w * yy).sum() / s
    cxx = (w * (xx - mx) ** 2).sum() / s
    cyy = (w * (yy - my) ** 2).sum() / s
    cxy = (w * (xx - mx) * (yy - my)).sum() / s
    return s, mx, my, np.array([[cxx, cxy], [cxy, cyy]])


def mirror_template(img, mask=None):
    """Reflect about the principal (major) axis through the flux-weighted centroid; flux renormalised."""
    s, mx, my, C = moments(img, mask)
    ev, vec = np.linalg.eigh(C)
    u = vec[:, 1]                                       # major-axis unit vector (x, y)
    R = 2 * np.outer(u, u) - np.eye(2)                  # reflection matrix about the axis
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(float)
    dx, dy = xx - mx, yy - my
    sx = mx + R[0, 0] * dx + R[0, 1] * dy               # R is its own inverse
    sy = my + R[1, 0] * dx + R[1, 1] * dy
    out = ndimage.map_coordinates(np.asarray(img, float), [sy, sx], order=3, mode="constant", cval=0.0)
    out = np.clip(out, 0, None)
    t = out.sum()
    return out * (np.clip(img, 0, None).sum() / t) if t > 0 else out


def smooth_template(img, mask=None):
    s, mx, my, C = moments(img, mask)
    Ci = np.linalg.inv(C + 1e-9 * np.eye(2))
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(float)
    d = np.stack([xx - mx, yy - my], -1)
    g = np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, Ci, d))
    return g * (s / g.sum())


def forecast_from_arc(arc_img, arc_mask, X, Y, alpha, counter_mask, src_sigma_as=0.07, psf=None, pix=None):
    """Direct counter-image forecast from the arc pixels only.

    arc_img: host-subtracted image (arc light); X, Y: pixel-centre coordinates (arcsec, lens-centred);
    alpha(X, Y) -> (ax, ay) deflection; counter_mask: pixels to forecast. Each arc pixel's flux is back-projected to
    beta = theta - alpha(theta) and deposited with an isotropic Gaussian of width src_sigma_as; the source surface
    brightness at a counter pixel is sum_i f_i G(beta_c - beta_i) / sum_i G(beta_a(i) ...) normalised so that the
    re-imaged ARC reproduces its own total flux (surface brightness conservation). Returns (direct_intrinsic,
    direct_convolved) on the full grid (zero outside counter_mask before convolution)."""
    ax, ay = alpha(X, Y)
    bx, by = X - ax, Y - ay
    a = arc_mask & np.isfinite(arc_img)
    fa = np.clip(arc_img[a], 0, None)
    bxa, bya = bx[a], by[a]

    def src(qx, qy):
        d2 = (qx[:, None] - bxa[None, :]) ** 2 + (qy[:, None] - bya[None, :]) ** 2
        return (np.exp(-0.5 * d2 / src_sigma_as ** 2) * fa[None, :]).sum(1)

    s_arc = src(bxa, bya)
    norm = fa.sum() / max(s_arc.sum(), 1e-30)          # re-imaged arc flux = observed arc flux
    out = np.zeros(arc_img.shape)
    c = counter_mask
    out[c] = norm * src(bx[c], by[c])
    return out, _conv(out, psf)


def nuisance_basis(template, mask):
    """7 columns on the mask: constant, x, y, template, d/dx, d/dy, scale (r . grad)."""
    yy, xx = np.mgrid[0:template.shape[0], 0:template.shape[1]].astype(float)
    ys, xs = np.nonzero(mask)
    x0, y0 = xs.mean(), ys.mean()
    gy, gx = np.gradient(template)
    cols = [np.ones_like(template), xx - x0, yy - y0, template, gx, gy, (xx - x0) * gx + (yy - y0) * gy]
    return np.stack([c[mask] for c in cols], 1)


def _proj_out(v, Bw):
    q, _ = np.linalg.qr(Bw)
    return v - q @ (q.T @ v)


def parity_score(data, sigma, direct, mirror, mask):
    """Inverse-error-weighted direct-minus-mirror pattern, nuisance-projected; positive favours direct.
    score = <d_perp, (data - (direct + mirror)/2)_perp> / |d_perp|, d = direct - mirror (weighted). A noiseless exact
    direct gives +|d_perp|/2, an exact mirror -|d_perp|/2. Returns (score, |d_perp|)."""
    w = 1.0 / np.asarray(sigma, float)[mask] if np.ndim(sigma) else np.full(mask.sum(), 1.0 / float(sigma))
    common = 0.5 * (direct + mirror)
    B = nuisance_basis(common, mask) * w[:, None]
    diff = _proj_out((direct - mirror)[mask] * w, B)
    nrm = np.linalg.norm(diff)
    if nrm <= 0:
        return 0.0, 0.0
    resid = _proj_out((data - common)[mask] * w, B)
    return float(diff @ resid / nrm), float(nrm)


def injection_power(blocks, sigma, direct, mirror, smooth, mask, n_cal=None, false_rate=0.05):
    """blocks: list of off-source residual patches (same shape as the templates). First n_cal blocks calibrate the
    acceptance threshold (the (1 - false_rate) quantile of the scores of injected MIRRORS, SMOOTH blobs and BLANKS),
    the rest evaluate. Returns recovery of direct injections and false identifications per rival class."""
    n = len(blocks)
    n_cal = n_cal or n // 2
    if n - n_cal < 10 or n_cal < 10:
        raise ValueError("need >= 10 calibration and >= 10 evaluation blocks")

    def sc(img):
        return parity_score(img, sigma, direct, mirror, mask)[0]

    cal = [sc(b + t) for b in blocks[:n_cal] for t in (mirror, smooth, np.zeros_like(direct))]
    thr = float(np.quantile(cal, 1 - false_rate))
    ev = blocks[n_cal:]
    rec = np.mean([sc(b + direct) > thr for b in ev])
    fm = np.mean([sc(b + mirror) > thr for b in ev])
    fs = np.mean([sc(b + smooth) > thr for b in ev])
    fb = np.mean([sc(b) > thr for b in ev])
    return dict(threshold=thr, n_cal=n_cal, n_eval=len(ev), recovery_direct=float(rec), false_mirror=float(fm),
                false_smooth=float(fs), false_blank=float(fb))


def parity_test(data, sigma, direct_int, mask, blocks, psf=None, n_cal=None):
    """direct_int: intrinsic (pre-PSF) direct forecast; returns the gated verdict and all numbers."""
    mirror_int = mirror_template(direct_int)
    direct, mirror = _conv(direct_int, psf), _conv(mirror_int, psf)
    smooth = _conv(smooth_template(direct_int), psf)
    a, b = direct[mask], mirror[mask]
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 1.0
    s, nrm = parity_score(data, sigma, direct, mirror, mask)
    pw = injection_power(blocks, sigma, direct, mirror, smooth, mask, n_cal)
    out = dict(corr_direct_mirror=corr, score=s, diff_norm=nrm, power=pw, corr_max=CORR_MAX, recovery_min=RECOVERY_MIN)
    if corr >= CORR_MAX or pw["recovery_direct"] < RECOVERY_MIN:
        out["result"] = "UNRESOLVABLE"
        out["why"] = ("direct and mirror forecasts indistinguishable (corr %.4f)" % corr if corr >= CORR_MAX else
                      "power %.0f%% < %.0f%%" % (100 * pw["recovery_direct"], 100 * RECOVERY_MIN))
    else:
        out["result"] = "DIRECT_FAVOURED" if s > pw["threshold"] else ("MIRROR_FAVOURED" if s < -pw["threshold"]
                                                                        else "UNDECIDED")
    return out
