"""Frontier prototype B1: discovery from what the model can't explain (PREDECLARATION_B1_B2.md, section B1).

Per 512 x 512 px patch (fit domain = patch + 64 px margin):
  1. detect every source on the inverse-variance detection stack (smoothed S/N > 3, >= 5 px, simple peak deblend);
  2. forward model: one elliptical Sersic per source (centre, r_e, n, q, PA), shape fitted on the stack and shared
     by all bands, per-band linear amplitudes (>= 0), convolved with the cell's empirical per-band PSF
     (v2core.CellContext cache); positive outliers clipped during each fit so unexplained light stays unexplained;
  3. residual minus its 48 px-mesh large-scale background; normalised per band
     z_b = G1(resid) / (sm_ratio_b * sqrt((s_b err_b)^2 + (0.10 model_b)^2));
  4. coherent excess map Zc = sum_b z_b / sqrt(5); unexplained-structure segments = connected pixels with
     Zc > 3 and z_b > 1 in at least 3 of the 5 bands (coherent across bands), >= 6 px;
  5. host score = max over segments of sum(Zc)/sqrt(npix), counting only segment pixels in the 0.3-3.0" annulus
     around the host centre (>= 6 such pixels), else 0.
All constants below are FIXED before T1 (see DESIGN.md). numpy + scipy only. Reuses (imports, never edits) cell.py,
v2/v2core.py, v2/inject_v2.py, v3/inject_v3.py.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import fft as sfft
from scipy import ndimage
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
for _p in (EXP, EXP / "v2", EXP / "v3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BANDS = ("f062", "f106", "f146", "f158", "f213")
DETECT = ("f106", "f146", "f158")
PIX = 0.0549835

# ----------------------------------------------------------------------------- frozen design constants
PARAMS = dict(
    version="B1-v1",
    core=512, margin=64,                       # patch core and fit-domain margin (px)
    eps=0.03,                                  # model-error fraction in the variance (as v2)
    det_smooth=1.0, det_thresh=3.0, det_minpix=5,
    peak_min=6.0, peak_frac=0.15, peak_sep=4,  # deblend: secondary peaks
    fit_half_min=12, fit_half_max=80,          # source stamp half-size (px): clip(3 r_seg + 8), r_seg from the peak's Voronoi share
    bright_peak=30.0,                          # detection peak S/N for bulge + disc (else one Sersic)
    clip_peak=15.0,                            # peak S/N for outlier clipping and a second Gauss-Seidel pass
    n_pass=2, clip_sn=3.0, clip_rmin_as=0.25, nfev1=12, nfev2=6, nfev_faint=10,
    eps_score=0.10,                            # model-error floor in the score variance
    bg_mesh=48,                                # residual large-scale background mesh (px), clipped-median, removed
    z_smooth=1.0, z_thresh=3.0, band_z=1.0, band_min=3, seg_minpix=6,
    r_in_as=0.3, r_out_as=3.0,
    os_core=5, core_half=3,                    # 7x7 px core oversampled x5
)
P = PARAMS


def params_sha256(extra=None):
    d = dict(PARAMS)
    if extra:
        d.update(extra)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def sersic_bn(n):
    return 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n * n)


# ----------------------------------------------------------------------------- PSF convolution cache
class Conv:
    def __init__(self, psfs):
        self.psfs = psfs
        self.k = next(iter(psfs.values())).shape[0]
        self.cache = {}

    def __call__(self, img, b):
        sh = img.shape
        key = (sh, b)
        if key not in self.cache:
            ps = tuple(sfft.next_fast_len(s + self.k - 1, real=True) for s in sh)
            self.cache[key] = (ps, sfft.rfft2(self.psfs[b], ps))
        ps, K = self.cache[key]
        out = sfft.irfft2(sfft.rfft2(img, ps) * K, ps)
        o = self.k // 2
        return out[o:o + sh[0], o:o + sh[1]]


# ----------------------------------------------------------------------------- patch container
class Patch:
    """D[b]: background-subtracted data (float64), SIG[b]: per-pixel noise sigma (s * err), valid: all-band mask.
    b in BANDS + ('stack',). x0, y0: cell pixel of patch-array pixel (0, 0). smr[b]: smoothed-noise ratio."""

    def __init__(self, D, SIG, valid, psfs, smr, x0=0, y0=0, name=""):
        self.D, self.SIG, self.valid = D, SIG, valid
        self.psfs, self.smr = psfs, smr
        self.x0, self.y0, self.name = x0, y0, name
        self.shape = valid.shape
        self.conv = Conv(psfs)


def clipped_median(v):
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    for _ in range(5):
        m = np.median(v)
        sd = 1.4826 * np.median(np.abs(v - m))
        v2 = v[(v < m + 2.5 * sd) & (v > m - 4 * sd)]
        if v2.size < 50:
            break
        v = v2
    return float(np.median(v))


def patch_from_arrays(img, err, valid, psfs, noise, x0=0, y0=0, name="", inject=None):
    """img/err: dict band -> float array (bands + 'stack'); err already the cell's err map (scaled here by s).
    inject: optional dict band -> array (same shape) added to the bands; the stack injection is the inverse-variance
    combination of the DETECT bands (as v2core.HostData does)."""
    D, SIG = {}, {}
    for b in list(BANDS) + ["stack"]:
        d = np.asarray(img[b], np.float64)
        if inject is not None:
            if b in inject:
                d = d + inject[b]
            elif b == "stack":
                num = np.zeros_like(d)
                den = np.zeros_like(d)
                for bb in DETECT:
                    if bb in inject:
                        e = np.asarray(err[bb], np.float64)
                        w = np.where(np.isfinite(e) & (e > 0), 1.0 / np.maximum(e, 1e-12) ** 2, 0)
                        num += w * inject[bb]
                        den += w
                d = d + np.where(den > 0, num / np.maximum(den, 1e-30), 0)
        D[b] = d
        SIG[b] = np.asarray(err[b], np.float64) * noise[b]["s"]
    v = valid.copy()
    for b in D:
        v &= np.isfinite(D[b]) & np.isfinite(SIG[b]) & (SIG[b] > 0)
    for b in D:
        D[b] = np.where(v, D[b] - clipped_median(D[b][v]), 0.0)
        SIG[b] = np.where(v, SIG[b], np.inf)
    smr = {b: noise[b].get("sm_ratio", 0.58) for b in D}
    return Patch(D, SIG, v, psfs, smr, x0, y0, name)


# ----------------------------------------------------------------------------- detection
def smooth_norm(a, valid, s):
    w = ndimage.gaussian_filter(valid.astype(float), s)
    return ndimage.gaussian_filter(np.where(valid, a, 0.0), s) / np.maximum(w, 1e-3)


def detect(pt):
    st, sg, v = pt.D["stack"], pt.SIG["stack"], pt.valid
    snr = smooth_norm(st, v, P["det_smooth"]) / (pt.smr["stack"] * np.where(np.isfinite(sg), sg, 1e30))
    lab, n = ndimage.label((snr > P["det_thresh"]) & v)
    mx = ndimage.maximum_filter(snr, size=5)
    srcs = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = lab[sl] == k
        npx = int(m.sum())
        if npx < P["det_minpix"]:
            continue
        sub = snr[sl]
        ys, xs = np.nonzero(m & (sub == mx[sl]) & (sub >= P["peak_min"]))
        vals = sub[ys, xs]
        order = np.argsort(-vals)
        kept = []
        if len(order) == 0:
            iy, ix = np.unravel_index(np.argmax(np.where(m, sub, -np.inf)), m.shape)
            kept = [(iy, ix, float(sub[iy, ix]))]
        else:
            top = vals[order[0]]
            for j in order:
                yy, xx, vv = ys[j], xs[j], vals[j]
                if kept and vv < max(P["peak_min"], P["peak_frac"] * top):
                    continue
                if all(np.hypot(yy - a, xx - b) >= P["peak_sep"] for a, b, _ in kept):
                    kept.append((yy, xx, float(vv)))
        # each peak's share of its segment: pixels nearer to it than to any other kept peak (Voronoi share)
        py_, px_ = np.nonzero(m)
        if len(kept) > 1:
            dd = np.stack([np.hypot(py_ - a, px_ - b) for a, b, _ in kept], 0)
            share = np.bincount(np.argmin(dd, 0), minlength=len(kept))
        else:
            share = np.array([npx])
        for (yy, xx, vv), ar in zip(kept, share):
            srcs.append(dict(x=float(xx + sl[1].start), y=float(yy + sl[0].start), peak=vv, label=k, npix=npx,
                             rseg=float(np.sqrt(max(ar, 1) / np.pi))))
    srcs.sort(key=lambda s: -s["peak"])
    return srcs, lab, snr


# ----------------------------------------------------------------------------- Sersic stamp model
def sersic_img(h, xc, yc, re, n, q, phi):
    """Unit-flux elliptical Sersic on a (2h+1)^2 stamp, centre (xc, yc) in stamp px; core oversampled."""
    N = 2 * h + 1
    g = np.arange(N, dtype=float)
    X, Y = g[None, :] - xc, g[:, None] - yc
    c, s = np.cos(phi), np.sin(phi)
    bn = sersic_bn(n)

    def prof(X, Y):
        u = X * c + Y * s
        w = (-X * s + Y * c) / q
        r = np.sqrt(u * u + w * w)
        return np.exp(-bn * ((r / re) ** (1.0 / n) - 1.0))

    img = prof(X, Y)
    k, o = P["core_half"], P["os_core"]
    ic, jc = int(round(yc)), int(round(xc))
    if k <= ic < N - k and k <= jc < N - k:
        sub = (np.arange((2 * k + 1) * o) + 0.5) / o - 0.5
        XX = (jc - k + sub)[None, :] - xc
        YY = (ic - k + sub)[:, None] - yc
        core = prof(XX, YY).reshape(2 * k + 1, o, 2 * k + 1, o).mean(axis=(1, 3))
        img[ic - k:ic + k + 1, jc - k:jc + k + 1] = core
    s_ = img.sum()
    return img / s_ if s_ > 0 else img


def moments_start(d, m, h):
    yy, xx = np.mgrid[0:2 * h + 1, 0:2 * h + 1]
    w = np.where(m, np.clip(d, 0, None), 0) * (np.hypot(xx - h, yy - h) < max(4, h * 0.6))
    s = w.sum()
    if s <= 0:
        return 2.0, 0.8, 0.0
    mx, my = (w * xx).sum() / s, (w * yy).sum() / s
    qxx = (w * (xx - mx) ** 2).sum() / s
    qyy = (w * (yy - my) ** 2).sum() / s
    qxy = (w * (xx - mx) * (yy - my)).sum() / s
    tr = qxx + qyy
    det = np.sqrt(max((qxx - qyy) ** 2 / 4 + qxy ** 2, 0))
    l1, l2 = tr / 2 + det, max(tr / 2 - det, 1e-3)
    return float(np.clip(np.sqrt(l1) * 1.2, 0.5, 40)), float(np.clip(np.sqrt(l2 / l1), 0.2, 1.0)), \
        float(0.5 * np.arctan2(2 * qxy, qxx - qyy))


def nnls_k(T, d, w):
    """Weighted least squares d ~ T a with a >= 0, K = T.shape[1] <= 2 (exhaustive active set)."""
    Tw = T * w[:, None]
    dw = d * w
    K = T.shape[1]
    best, ba = None, np.zeros(K)
    sets = [list(range(K))] + ([[0], [1]] if K == 2 else [])
    for act in sets:
        A = Tw[:, act]
        G = A.T @ A
        try:
            c = np.linalg.solve(G + 1e-12 * np.trace(G) * np.eye(len(act)), A.T @ dw)
        except np.linalg.LinAlgError:
            continue
        if (c < 0).any():
            continue
        r = dw - A @ c
        v = float(r @ r)
        if best is None or v < best:
            best = v
            ba = np.zeros(K)
            ba[act] = c
    return ba


def components(h, p, two):
    if two:
        x, y, lre1, n1, q1, phi1, lre2, q2, phi2 = p
        return [sersic_img(h, x, y, np.exp(lre1), n1, q1, phi1), sersic_img(h, x, y, np.exp(lre2), 1.0, q2, phi2)]
    x, y, lre, n, q, phi = p
    return [sersic_img(h, x, y, np.exp(lre), n, q, phi)]


class Fitter:
    """Gauss-Seidel forward model of the sources in a patch (brightest first). Bright sources (detection peak S/N >=
    bright_peak) get bulge (free n) + exponential disc sharing a centre; others one Sersic. Per-band linear amplitudes
    per component (>= 0); shapes fitted on the stack and shared by the bands."""

    def __init__(self, pt, srcs, lab):
        self.pt, self.srcs, self.lab = pt, srcs, lab
        ny, nx = pt.shape
        self.M = {b: np.zeros((ny, nx)) for b in list(BANDS) + ["stack"]}
        for s in srcs:
            s["h"] = int(np.clip(3.0 * s["rseg"] + 8, P["fit_half_min"], P["fit_half_max"]))
            s["two"] = s["peak"] >= P["bright_peak"]
            s["amp"] = {}
            s["tmpl"] = None
            s["shape"] = None

    def stamp_slices(self, s):
        ny, nx = self.pt.shape
        h = s["h"]
        ic, jc = int(round(s["y"])), int(round(s["x"]))
        y0, y1, x0, x1 = ic - h, ic + h + 1, jc - h, jc + h + 1
        sy0, sx0 = max(0, -y0), max(0, -x0)
        sy1 = 2 * h + 1 - max(0, y1 - ny)
        sx1 = 2 * h + 1 - max(0, x1 - nx)
        return (slice(max(y0, 0), min(y1, ny)), slice(max(x0, 0), min(x1, nx))), (slice(sy0, sy1), slice(sx0, sx1)), ic, jc

    def _place(self, b, s, sign):
        if s.get("tmpl") is None or b not in s["amp"]:
            return
        ps, ss = s["sl"]
        for k, a in enumerate(s["amp"][b]):
            if a != 0:
                self.M[b][ps] += sign * a * s["tmpl"][b][k][ss]

    def fit_source(self, s, first):
        pt = self.pt
        ps, ss, ic, jc = self.stamp_slices(s)
        s["sl"] = (ps, ss)
        h = s["h"]
        N = 2 * h + 1
        two = s["two"]
        bright = s["peak"] >= P["clip_peak"]
        for b in self.M:
            self._place(b, s, -1)                   # remove own model before refitting
        s["amp"] = {}
        d = np.zeros((N, N))
        sig = np.full((N, N), np.inf)
        d[ss] = pt.D["stack"][ps] - self.M["stack"][ps]
        sig[ss] = pt.SIG["stack"][ps]
        val = np.zeros((N, N), bool)
        val[ss] = pt.valid[ps]
        other = np.zeros((N, N), bool)
        if first:                                   # pass 1: other segments masked; later passes: subtracted
            lb = self.lab[ps]
            other[ss] = (lb > 0) & (lb != s["label"])
            other = ndimage.binary_dilation(other, iterations=2)
        ox, oy = jc - h, ic - h                     # stamp origin in patch px
        xc, yc = s["x"] - ox, s["y"] - oy
        if s["shape"] is None:
            re0, q0, phi0 = moments_start(d, val & ~other, h)
            if two:
                p0 = np.array([xc, yc, np.log(max(0.35, 0.4 * re0)), 3.0, q0, phi0, np.log(max(0.6, 1.2 * re0)), q0, phi0])
            else:
                p0 = np.array([xc, yc, np.log(re0), 1.5, q0, phi0])
        else:
            p0 = np.array(s["shape"], float)
            p0[0] -= ox
            p0[1] -= oy
        lo = [xc - 2.5, yc - 2.5, np.log(0.3), 0.3, 0.15, -2 * np.pi]
        hi = [xc + 2.5, yc + 2.5, np.log(60.0), 6.0, 1.0, 3 * np.pi]
        if two:
            lo += [np.log(0.5), 0.15, -2 * np.pi]
            hi += [np.log(120.0), 1.0, 3 * np.pi]
        lo, hi = np.array(lo), np.array(hi)
        p0 = np.clip(p0, lo + 1e-6, hi - 1e-6)
        yy, xx = np.mgrid[0:N, 0:N]
        clip = np.zeros((N, N), bool)
        if not first and s.get("clip") is not None:   # later passes reuse the pass-1 clip map: one short fit
            clip = s["clip"]
        n_it = (2 if first else 1) if bright else 1
        for it in range(n_it):        # fit, clip positive outliers (>3 sigma, r > 0.25"), refit once
            m = val & ~other & ~clip
            if m.sum() < 8:
                break
            dm = d[m]
            w = 1.0 / np.sqrt(sig[m] ** 2 + (P["eps"] * np.clip(dm, 0, None)) ** 2)

            def resid(p):
                T = np.stack([pt.conv(u, "stack")[m] for u in components(h, p, two)], 1)
                return (dm - T @ nnls_k(T, dm, w)) * w

            nf = ((P["nfev1"] if (it == 0 and first) else P["nfev2"])) if bright else P["nfev_faint"]
            r = least_squares(resid, p0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=nf, diff_step=1e-3)
            p0 = r.x
            if it == n_it - 1:
                break
            Tf = [pt.conv(u, "stack") for u in components(h, p0, two)]
            T = np.stack([t[m] for t in Tf], 1)
            a = nnls_k(T, dm, w)
            res = d - sum(ak * t for ak, t in zip(a, Tf))
            snr = smooth_norm(res, val, 1.0) / (pt.smr["stack"] * np.where(np.isfinite(sig), sig, 1e30))
            rr = np.hypot(xx - p0[0], yy - p0[1]) * PIX
            newclip = ndimage.binary_dilation((snr > P["clip_sn"]) & (rr > P["clip_rmin_as"]) & val & ~other,
                                              iterations=2)
            if newclip.sum() == 0:
                break
            clip = newclip
        sh = np.array(p0, float)
        sh[0] += ox
        sh[1] += oy
        s["shape"] = sh                              # patch coordinates
        s["fitmask"] = val & ~clip & ~other
        s["clip"] = clip
        us = components(h, p0, two)
        s["tmpl"] = {b: [pt.conv(u, b) for u in us] for b in self.M}
        self.fit_amps(s, self.M.keys())

    def fit_amps(self, s, bands):
        pt = self.pt
        ps, ss = s["sl"]
        m = s["fitmask"][ss] & pt.valid[ps]
        if m.sum() < 3:
            return
        for b in bands:
            self._place(b, s, -1)
            d = (pt.D[b][ps] - self.M[b][ps])[m]
            sg = pt.SIG[b][ps][m]
            w = 1.0 / np.sqrt(sg ** 2 + (P["eps"] * np.clip(d, 0, None)) ** 2)
            T = np.stack([t[ss][m] for t in s["tmpl"][b]], 1)
            s["amp"][b] = nnls_k(T, d, w)
            self._place(b, s, +1)

    def run(self):
        for ip in range(P["n_pass"]):
            for s in self.srcs:
                if ip == 0 or s["peak"] >= P["clip_peak"]:
                    self.fit_source(s, first=(ip == 0))
                else:
                    self.fit_amps(s, self.M.keys())
        for s in self.srcs:                         # final per-band amplitude sweep, shapes fixed
            if s["tmpl"] is not None:
                self.fit_amps(s, self.M.keys())
        return self.M


def active_sources(srcs, hosts):
    """Sources whose stamp reaches a host's 0-3.3" disc, plus sources whose stamps overlap those (their neighbours).
    Sources out of reach of every scored host cannot change any host score and are not fitted (cost only)."""
    if not hosts:
        return []
    H = np.array([(hx, hy) for _, hx, hy in hosts])
    rd = (P["r_out_as"] + 0.3) / PIX
    for s in srcs:
        s["h"] = int(np.clip(3.0 * s["rseg"] + 8, P["fit_half_min"], P["fit_half_max"]))
    act = set()
    for i, s in enumerate(srcs):
        if (np.hypot(H[:, 0] - s["x"], H[:, 1] - s["y"]) <= rd + s["h"] * 1.42).any():
            act.add(i)
    first = list(act)
    for i, s in enumerate(srcs):
        if i in act:
            continue
        for j in first:
            t = srcs[j]
            if abs(t["x"] - s["x"]) <= t["h"] + s["h"] and abs(t["y"] - s["y"]) <= t["h"] + s["h"]:
                act.add(i)
                break
    return [srcs[i] for i in sorted(act)]       # srcs are sorted bright-first; order kept

# ----------------------------------------------------------------------------- residual score
def bg_mesh(R, valid, mesh):
    """Large-scale residual background: median per mesh x mesh block, 3x3 median-filtered, bilinear."""
    ny, nx = R.shape
    py, px = (-ny) % mesh, (-nx) % mesh
    A = np.pad(np.where(valid, R, np.nan), ((0, py), (0, px)), constant_values=np.nan)
    gy, gx = A.shape[0] // mesh, A.shape[1] // mesh
    blk = A.reshape(gy, mesh, gx, mesh).transpose(0, 2, 1, 3).reshape(gy, gx, -1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(blk, -1)
    med = ndimage.median_filter(np.where(np.isfinite(med), med, 0.0), 3, mode="nearest")
    Y, X = np.meshgrid((np.arange(ny) + 0.5) / mesh - 0.5, (np.arange(nx) + 0.5) / mesh - 0.5, indexing="ij")
    return ndimage.map_coordinates(med, [Y, X], order=1, mode="nearest")


def residual_maps(pt, M):
    zs = []
    for b in BANDS:
        R = pt.D[b] - M[b]
        R = R - bg_mesh(R, pt.valid, P["bg_mesh"])
        sg = np.where(np.isfinite(pt.SIG[b]), pt.SIG[b], 1e30)
        z = smooth_norm(R, pt.valid, P["z_smooth"]) / (pt.smr[b] * np.sqrt(sg ** 2 + (P["eps_score"] * M[b]) ** 2))
        zs.append(np.where(pt.valid, z, 0.0))
    Z = np.array(zs)
    Zc = Z.sum(0) / np.sqrt(len(BANDS))
    nb = (Z > P["band_z"]).sum(0)
    seg = (Zc > P["z_thresh"]) & (nb >= P["band_min"]) & pt.valid
    lab, _ = ndimage.label(seg)
    return Zc, nb, lab


def host_score(Zc, lab, hx, hy):
    """Strongest unexplained coherent structure within 0.3-3.0" of the host at patch pixel (hx, hy)."""
    R = int(np.ceil(P["r_out_as"] / PIX)) + 2
    ny, nx = Zc.shape
    y0, y1 = max(0, int(hy) - R), min(ny, int(hy) + R + 2)
    x0, x1 = max(0, int(hx) - R), min(nx, int(hx) + R + 2)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(xx - hx, yy - hy) * PIX
    ann = (rr >= P["r_in_as"]) & (rr <= P["r_out_as"])
    L = lab[y0:y1, x0:x1]
    Zs = Zc[y0:y1, x0:x1]
    best, info = 0.0, None
    for k in np.unique(L[ann & (L > 0)]):
        m = ann & (L == k)
        n = int(m.sum())
        if n < P["seg_minpix"]:
            continue
        sc = float(Zs[m].sum() / np.sqrt(n))
        if sc > best:
            w = Zs[m]
            best = sc
            info = dict(npix=n, r_as=float((w * rr[m]).sum() / w.sum()), zmax=float(w.max()))
    return best, info


def score_patch(pt, hosts):
    """hosts: list of (key, x, y) in patch pixels. Returns list of dicts and patch stats."""
    srcs, lab, _ = detect(pt)
    act = active_sources(srcs, hosts)
    F = Fitter(pt, act, lab)
    M = F.run()
    Zc, nb, zlab = residual_maps(pt, M)
    out = []
    for key, hx, hy in hosts:
        sc, info = host_score(Zc, zlab, hx, hy)
        out.append(dict(key=key, score=sc, seg=info))
    return out, dict(n_src=len(srcs), n_fit=len(act), maps=(Zc, zlab, M))
