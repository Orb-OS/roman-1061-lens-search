"""Core of the Roman full-field strong-lens search: host modelling, arc finding, colour, injection.

numpy + scipy only (scipy arrives as a pinned dependency of roman_datamodels in the approved scratch venv).
All angles in arcsec unless named *_px. Images are surface brightness (MJy/sr) as in the L3 coadds.
"""
import numpy as np
from scipy import ndimage

AB_ZP_JY = 3631.0
RAD2AS = 206264.806


# ----------------------------------------------------------------------------- photometric units
def mag_to_mjysr_sum(mag, pixscale):
    """Total flux of an AB magnitude expressed as a sum over pixels of MJy/sr values."""
    jy = AB_ZP_JY * 10 ** (-0.4 * mag)
    pix_sr = (pixscale / RAD2AS) ** 2
    return jy / 1e6 / pix_sr


def sum_to_mag(s, pixscale):
    pix_sr = (pixscale / RAD2AS) ** 2
    jy = s * 1e6 * pix_sr
    return -2.5 * np.log10(np.maximum(jy, 1e-30) / AB_ZP_JY)


# ----------------------------------------------------------------------------- host model
def moments(img, mask, cx, cy, rmax_px):
    """Flux-weighted second moments inside rmax: returns (q, pa_rad)."""
    ny, nx = img.shape
    y, x = np.mgrid[0:ny, 0:nx]
    dx, dy = x - cx, y - cy
    w = np.where((dx * dx + dy * dy < rmax_px ** 2) & mask, np.clip(img, 0, None), 0.0)
    s = w.sum()
    if s <= 0:
        return 1.0, 0.0
    qxx, qyy, qxy = (w * dx * dx).sum() / s, (w * dy * dy).sum() / s, (w * dx * dy).sum() / s
    tr = qxx + qyy
    det = np.sqrt(max((qxx - qyy) ** 2 / 4 + qxy ** 2, 0))
    l1, l2 = tr / 2 + det, max(tr / 2 - det, 1e-6)
    return float(np.sqrt(l2 / l1)), float(0.5 * np.arctan2(2 * qxy, qxx - qyy))


def elliptical_radius(shape, cx, cy, q, pa):
    ny, nx = shape
    y, x = np.mgrid[0:ny, 0:nx]
    dx, dy = x - cx, y - cy
    c, s = np.cos(pa), np.sin(pa)
    xp = dx * c + dy * s
    yp = -dx * s + dy * c
    return np.sqrt(xp ** 2 + (yp / max(q, 0.2)) ** 2)


def fit_shape(img, mask, cx, cy, rmax_px, dr_px=1.0, rfit_px=(2.0, 30.0)):
    """Axis ratio and position angle minimising the scatter about a binned elliptical-annulus mean profile.

    Coarse grid then a local refinement. Uses pixels between rfit_px radii (inner core excluded: PSF-dominated).
    """
    ny, nx = img.shape
    y, x = np.mgrid[0:ny, 0:nx]
    dx, dy = x - cx, y - cy
    rc = np.hypot(dx, dy)
    sel = mask & (rc >= rfit_px[0]) & (rc <= min(rfit_px[1], rmax_px))
    v, dxs, dys = img[sel].astype(np.float64), dx[sel], dy[sel]
    nb = int(rmax_px / dr_px) + 2

    def cost(q, pa):
        c, s = np.cos(pa), np.sin(pa)
        r = np.sqrt((dxs * c + dys * s) ** 2 + ((-dxs * s + dys * c) / q) ** 2)
        k = np.minimum((r / dr_px).astype(int), nb - 1)
        cnt = np.bincount(k, minlength=nb)
        mean = np.bincount(k, v, minlength=nb) / np.maximum(cnt, 1)
        return float(np.abs(v - mean[k]).sum())

    best = (cost(1.0, 0.0), 1.0, 0.0)
    for q in np.arange(0.3, 1.0, 0.1):
        for pa in np.radians(np.arange(0, 180, 10)):
            c = cost(q, pa)
            if c < best[0]:
                best = (c, q, pa)
    _, q0, pa0 = best
    for q in np.clip(q0 + np.arange(-0.08, 0.081, 0.02), 0.2, 1.0):
        for pa in pa0 + np.radians(np.arange(-8, 8.1, 2)):
            c = cost(q, pa)
            if c < best[0]:
                best = (c, q, pa)
    return float(best[1]), float(best[2])


def host_model(img, mask, cx, cy, rmax_px, dr_px=1.0):
    """Isophote-like model: per-ring robust fit of azimuthal harmonics m=0,2,4 with one-sided clipping.

    Each ring of width dr_px is sampled by the pixels it contains. Positive outliers (arcs, neighbours) are clipped
    iteratively at 2.5 sigma above, 4 sigma below. Coefficients are smoothed over 3 rings and evaluated per pixel.
    Returns model, residual, (q, pa) where q, pa are a single-ellipse summary for reporting only.
    """
    ny, nx = img.shape
    y, x = np.mgrid[0:ny, 0:nx]
    dx, dy = x - cx, y - cy
    R = np.hypot(dx, dy)
    TH = np.arctan2(dy, dx)
    nr = int(rmax_px / dr_px) + 1
    k = np.minimum((R / dr_px).astype(int), nr)
    NH = 9
    coef = np.full((nr, NH), np.nan)
    for i in range(nr):
        sel = (k == i) & mask
        if sel.sum() < 8:
            continue
        v, t = img[sel].astype(np.float64), TH[sel]
        A = np.stack([np.ones_like(t)] + [f(m * t) for m in (2, 4, 6, 8) for f in (np.cos, np.sin)], 1)
        if i < 2:
            A = A[:, :1]
        elif sel.sum() < 40:
            A = A[:, :5]
        keep = np.ones(v.size, bool)
        c = None
        for _ in range(5):
            if keep.sum() < A.shape[1] + 3:
                break
            c, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
            res = v - A @ c
            s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-12
            new = (res < 2.5 * s) & (res > -4 * s)
            if (new == keep).all():
                break
            keep = new
        if c is not None:
            coef[i, :] = 0.0
            coef[i, :len(c)] = c
    good = np.isfinite(coef[:, 0])
    if good.sum() < 3:
        return np.zeros_like(img), img.copy(), (1.0, 0.0)
    idx = np.arange(nr)
    for j in range(NH):
        coef[:, j] = np.interp(idx, idx[good], coef[good, j])
        if nr > 4:
            coef[2:, j] = ndimage.uniform_filter1d(coef[2:, j], 3, mode="nearest")
    rr = np.clip(R / dr_px - 0.5, 0, nr - 1)
    cj = [np.interp(rr, idx, coef[:, j]) for j in range(NH)]
    model = cj[0].copy()
    for h, m in enumerate((2, 4, 6, 8)):
        model += cj[1 + 2 * h] * np.cos(m * TH) + cj[2 + 2 * h] * np.sin(m * TH)
    outer = R > rmax_px
    model[outer] = coef[-1, 0]
    q, pa = moments(model, mask, cx, cy, min(rmax_px, 20))   # reporting summary only
    return model, img - model, (q, pa)


def host_model_annulus(img, mask, cx, cy, rmax_px, dr_px=1.0):
    """Elliptical-annulus median model of the host light (robust to arcs, which occupy few azimuths).

    Median per elliptical annulus is insensitive to a tangential arc covering < half the annulus, which is the
    property that keeps arcs in the residual. Returns model, residual, (q, pa).
    """
    q, pa = fit_shape(img, mask, cx, cy, rmax_px, dr_px)
    r = elliptical_radius(img.shape, cx, cy, q, pa)
    edges = np.arange(0, rmax_px + dr_px, dr_px)
    idx = np.digitize(r, edges) - 1
    prof = np.zeros(len(edges))
    for i in range(len(edges) - 1):
        sel = (idx == i) & mask
        prof[i] = np.median(img[sel]) if sel.sum() >= 5 else (prof[i - 1] if i else 0.0)
    centres = 0.5 * (edges[:-1] + edges[1:])
    model = np.interp(r, centres, prof[:-1], right=prof[-2])
    model[r > rmax_px] = np.interp(rmax_px, centres, prof[:-1])
    return model, img - model, (q, pa)


# ----------------------------------------------------------------------------- arc finder
def polar_unwrap(img, cx, cy, rmin_px, rmax_px, nr, nth):
    r = np.linspace(rmin_px, rmax_px, nr)
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    rr, tt = np.meshgrid(r, th, indexing="ij")
    xs, ys = cx + rr * np.cos(tt), cy + rr * np.sin(tt)
    return ndimage.map_coordinates(img, [ys, xs], order=1, mode="constant", cval=np.nan), r, th


def find_arcs(snr, valid, cx, cy, pixscale, rmin=0.35, rmax=3.2, thresh=2.0, min_pix=8, rad_width_floor=0.25):
    """Segment positive-S/N residual around a host and characterise each segment geometrically.

    snr: residual / noise, smoothed by the caller with a PSF-sized kernel. Segments at the host centre are dropped.
    Returns list of dicts: integrated S/N, radius, radial width, azimuthal extent, length/width, curvature fit.
    """
    seg_img = np.where(valid, snr, 0.0)
    lab, n = ndimage.label(seg_img > thresh)
    out = []
    if n == 0:
        return out
    ny, nx = snr.shape
    y, x = np.mgrid[0:ny, 0:nx]
    dx, dy = (x - cx) * pixscale, (y - cy) * pixscale
    R = np.hypot(dx, dy)
    TH = np.arctan2(dy, dx)
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = lab[sl] == k
        npx = int(m.sum())
        if npx < min_pix:
            continue
        r_k, th_k, s_k = R[sl][m], TH[sl][m], snr[sl][m]
        w = np.clip(s_k, 0, None)
        rbar = float((w * r_k).sum() / w.sum())
        if not (rmin <= rbar <= rmax):
            continue
        # azimuthal extent with wrap handling
        c, s = (w * np.cos(th_k)).sum(), (w * np.sin(th_k)).sum()
        th0 = np.arctan2(s, c)
        dth = np.angle(np.exp(1j * (th_k - th0)))
        ext = float(np.ptp(dth))
        tang_len = ext * rbar
        rad_w = float(2.355 * np.sqrt((w * (r_k - rbar) ** 2).sum() / w.sum()))
        # straight-vs-curved: fit radius as const (arc centred on host) versus a straight line's radius profile
        # A straight segment at impact parameter b has r = b / cos(dth - phi). Compare residuals.
        res_arc = float(np.sqrt((w * (r_k - rbar) ** 2).sum() / w.sum()))
        b = rbar * np.cos(dth).mean() if ext > 0 else rbar
        r_line = b / np.clip(np.cos(dth), 0.2, None)
        res_line = float(np.sqrt((w * (r_k - r_line) ** 2).sum() / w.sum()))
        # orientation of the segment's principal axis relative to the tangential direction
        xs_, ys_ = dx[sl][m], dy[sl][m]
        mx, my = (w * xs_).sum() / w.sum(), (w * ys_).sum() / w.sum()
        cxx = (w * (xs_ - mx) ** 2).sum() / w.sum()
        cyy = (w * (ys_ - my) ** 2).sum() / w.sum()
        cxy = (w * (xs_ - mx) * (ys_ - my)).sum() / w.sum()
        ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
        tang = np.arctan2(my, mx) + np.pi / 2
        misalign = float(np.degrees(abs(np.angle(np.exp(2j * (ang - tang)))) / 2))
        ev = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
        lw = float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))
        # circle fit (Kasa) to the segment pixels: radius of curvature and centre offset from the host
        try:
            A = np.stack([xs_, ys_, np.ones_like(xs_)], 1) * np.sqrt(w)[:, None]
            bb = (xs_ ** 2 + ys_ ** 2) * np.sqrt(w)
            (ca, cb, cc), *_ = np.linalg.lstsq(A, bb, rcond=None)
            xc, yc = ca / 2, cb / 2
            rc = float(np.sqrt(max(cc + xc ** 2 + yc ** 2, 0)))
            coff = float(np.hypot(xc, yc))
        except np.linalg.LinAlgError:
            rc, coff = float("inf"), float("inf")
        out.append(dict(curv_radius=rc, curv_centre_off=coff, label=k, npix=npx, sn_int=float(s_k.sum() / np.sqrt(npx)), sn_peak=float(s_k.max()),
                        radius=rbar, rad_width=rad_w, az_extent_deg=float(np.degrees(ext)), tang_len=tang_len,
                        length_width=lw, polar_elong=float(tang_len / max(rad_width_floor, rad_w)),
                        misalign_deg=misalign, curv_gain=(res_line - res_arc),
                        mid_dx=float(rbar * np.cos(th0)), mid_dy=float(rbar * np.sin(th0)), theta0=float(th0)))
    return out


def counter_image(snr, valid, cx, cy, pixscale, arc, thresh=2.0):
    """Peak smoothed S/N within a 60-degree wedge opposite the arc, at 0.3-1.3x its radius (SIS counter-image)."""
    ny, nx = snr.shape
    y, x = np.mgrid[0:ny, 0:nx]
    dx, dy = (x - cx) * pixscale, (y - cy) * pixscale
    R, TH = np.hypot(dx, dy), np.arctan2(dy, dx)
    opp = np.abs(np.angle(np.exp(1j * (TH - arc["theta0"] - np.pi)))) < np.radians(30)
    sel = opp & (R > 0.3 * arc["radius"]) & (R < 1.3 * arc["radius"]) & (R > 0.25) & valid
    return float(np.nanmax(np.where(sel, snr, np.nan))) if sel.any() else float("nan")


# ----------------------------------------------------------------------------- injection
def sis_lensed_source(shape, cx, cy, pixscale, theta_e, beta_x, beta_y, re_src, n_src, q_src, pa_src,
                      total, psf_fwhm, oversample=3):
    """Singular isothermal sphere lensing of an elliptical Sersic source, PSF-convolved, normalised to `total`.

    Ray-tracing on an oversampled grid: beta = theta - theta_E * theta/|theta|. Returns image (same units as total
    per pixel sum) and the lensed-light mask (>5% of peak) used to define the recovery target.
    """
    ny, nx = shape
    o = oversample
    yy, xx = np.mgrid[0:ny * o, 0:nx * o]
    tx = ((xx + 0.5) / o - 0.5 - cx) * pixscale
    ty = ((yy + 0.5) / o - 0.5 - cy) * pixscale
    r = np.hypot(tx, ty) + 1e-9
    bx = tx - theta_e * tx / r - beta_x
    by = ty - theta_e * ty / r - beta_y
    c, s = np.cos(pa_src), np.sin(pa_src)
    u = bx * c + by * s
    v = (-bx * s + by * c) / q_src
    rs = np.hypot(u, v)
    bn = 2 * n_src - 1 / 3 + 0.009876 / n_src
    img = np.exp(-bn * ((rs / re_src) ** (1 / n_src) - 1))
    img = img.reshape(ny, o, nx, o).mean(axis=(1, 3))
    sig = psf_fwhm / 2.355 / pixscale
    img = ndimage.gaussian_filter(img, sig)
    img *= total / img.sum()
    return img, img > 0.05 * img.max()
