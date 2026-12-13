"""Detector v2 core: joint parametric host + SIE-lens + source fit on all five Roman L3 bands.

Per host (12" cutout, fit region R <= 3.4"):
  host   = double Sersic (free-n bulge + exponential disc), shared shape across bands, per-band amplitudes,
           convolved with an empirical per-band PSF built from isolated stars in the same cell;
  lens   = SIE (theta_E, q, phi) centred on the host light centre, plus external shear (g1, g2);
  source = elliptical exponential (bx, by, r_s, q_s, phi_s) with per-band amplitudes.
Alternative ("no lens") = the same host plus one free unlensed elliptical exponential component.
Score = Delta BIC (alt - lens) with chi^2 and N divided by an empirical correlated-noise factor f per band
(aperture-sum variance on source-free sky patches / independent-pixel expectation).
Physical checks taken from the fit: predicted counter-image (>= 5 sigma) present; colour consistency across
images; arc tangential with curvature centred on the lens.

numpy + scipy only. Reuses (imports, never edits) cell.py and review_records/phys/lensmodel.py.
"""
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # small matrices; avoid oversubscription
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import fft as sfft
from scipy import ndimage
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "review_records" / "phys"))
import cell as C          # noqa: E402  (read-only reuse)
import lensmodel as LM    # noqa: E402  (read-only reuse: SIE deflection, numerically checked)

BANDS = ("f062", "f106", "f146", "f158", "f213")
PIX = C.PIX
HALF = 109                 # 12.0" cutout (219 px)
RFIT_AS = 3.4              # fit-region radius
RCORE_AS = 0.12            # innermost pixels excluded (PSF-core mismatch)
MARGIN = 16                # model domain margin (px) for PSF wings
EPS = 0.03                 # host-model fractional error term in the pixel variance (pre-stated)
PSF_HALF = 20              # empirical PSF stamp 41x41 px (2.25")
SCREEN_SN = 5.0            # pre-screen: a residual segment with aperture S/N >= 5 at 0.3-3.2" is needed to fit lenses
OS_LENS = 1                # ray-tracing sampling in the fitter (native pixels; 2 is supported but 4x slower)
VERSION = "v2.2"          # D7: graded counter-image LLR + cascade/ensemble API (scorer core as v2.1)
_V21 = "v2.1"          # D6: free host and lens centres (+-1 px) in both models; multi-start stage 1


# ============================================================================ PSF and noise (per cell)
def build_psf(cell, cat, arr, half=PSF_HALF):
    """Empirical PSF: median of recentred, flux-normalised isolated unsaturated stars (cell.select_stars)."""
    idx = C.select_stars(cat)
    big = half + 6
    stamps = []
    yy, xx = np.mgrid[0:2 * big + 1, 0:2 * big + 1]
    for i in idx:
        c, cen = cell.cutout(arr, cat["x_centroid"][i], cat["y_centroid"][i], big)
        if c is None or not np.isfinite(c).all():
            continue
        r = np.hypot(xx - big, yy - big)
        c = c - np.median(c[r > half])
        mx, my = cen
        for _ in range(4):
            w = np.clip(c, 0, None) * (np.hypot(xx - mx, yy - my) < 4)
            if w.sum() <= 0:
                break
            mx, my = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
        sh = ndimage.shift(c, (big - my, big - mx), order=3, mode="nearest")
        st = sh[6:-6, 6:-6]
        f = st[np.hypot(*np.mgrid[-half:half + 1, -half:half + 1]) <= 12].sum()
        if not np.isfinite(f) or f <= 0:
            continue
        stamps.append(st / f)
    if len(stamps) < 8:
        return None, len(stamps)
    S = np.array(stamps)
    med = np.median(S, 0)
    d = np.array([np.abs(s - med).sum() for s in S])
    keep = d <= np.percentile(d, 80)
    psf = np.median(S[keep], 0)
    rr = np.hypot(*np.mgrid[-half:half + 1, -half:half + 1])
    psf = np.where(rr <= half, psf, 0.0)
    psf = np.where((rr > 5) & (psf < 0), 0.0, psf)
    psf /= psf.sum()
    return psf.astype(np.float64), int(keep.sum())


def psf_fwhm(psf):
    """Gaussian-equivalent FWHM (arcsec) from second moments inside r < 7 px (same estimator as cell.measure_psf)."""
    h = psf.shape[0] // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    w = np.clip(psf, 0, None) * (np.hypot(xx, yy) <= 7)
    var = (w * (xx ** 2 + yy ** 2)).sum() / w.sum() / 2
    return float(2.355 * np.sqrt(var) * PIX)


def gauss_psf(fwhm_as, half=PSF_HALF):
    s = fwhm_as / 2.355 / PIX
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    g = np.exp(-0.5 * (xx ** 2 + yy ** 2) / s ** 2)
    return g / g.sum()


def noise_calib(arr, err, rng, n=600, box=31, ap_r_as=0.3):
    """Correlated-noise calibration from random source-free sky patches.

    s = robust pixel std / median err (err-map scale), f = var(aperture sums) / (N_ap * pixel var)."""
    ny, nx = arr.shape
    h = box // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    ap = np.hypot(xx, yy) <= ap_r_as / PIX
    cand = []
    tries = 0
    while len(cand) < 3 * n and tries < 30 * n:
        tries += 1
        y, x = rng.integers(h + 50, ny - h - 50), rng.integers(h + 50, nx - h - 50)
        p = arr[y - h:y + h + 1, x - h:x + h + 1]
        e = err[y - h:y + h + 1, x - h:x + h + 1]
        if not (np.isfinite(p).all() and np.isfinite(e).all() and (e > 0).all()):
            continue
        cand.append((p.astype(np.float64), float(np.median(e))))
    sms = [ndimage.gaussian_filter(p - np.median(p), 1.5) for p, _ in cand]
    allv = np.concatenate([s.ravel() for s in sms])
    sd_sm = 1.4826 * np.median(np.abs(allv - np.median(allv)))
    # source-free: no smoothed pixel above +4 or below -6 sigma of the smoothed-noise distribution
    ok = np.array([(s.max() < 4 * sd_sm) and (s.min() > -6 * sd_sm) for s in sms])
    sel = [cand[i] for i in np.nonzero(ok)[0][:n]]
    pix = np.concatenate([(p - np.median(p)).ravel() for p, _ in sel])
    sig = 1.4826 * np.median(np.abs(pix - np.median(pix)))
    sums = np.array([(p - np.median(p))[ap].sum() for p, _ in sel])
    sig_ap = 1.4826 * np.median(np.abs(sums - np.median(sums)))
    f = sig_ap ** 2 / (ap.sum() * sig ** 2)
    smv = np.concatenate([ndimage.gaussian_filter(p - np.median(p), 1.0)[4:-4, 4:-4].ravel() for p, _ in sel])
    sm_ratio = 1.4826 * np.median(np.abs(smv - np.median(smv))) / sig
    return {"s": float(sig / np.median([e for _, e in sel])), "f": float(max(f, 1.0)), "sigma_pix": float(sig),
            "sm_ratio": float(sm_ratio),
            "n_patches": len(sel), "n_ap": int(ap.sum())}


class CellContext:
    """One loaded skycell plus its PSFs and noise calibration (cached to v2work/ctx_<cell>.json/.npz)."""

    def __init__(self, data_dir, cell, cache_dir=None, psf_mode="empirical"):
        t0 = time.time()
        self.cell = C.Cell(data_dir, cell)
        self.name = cell
        self.cat = C.load_catalogue(self.cell.catfile)
        self.bands = [b for b in BANDS if b in self.cell.img]
        cache = Path(cache_dir) / ("ctx_%s" % cell) if cache_dir else None
        if cache is not None and cache.with_suffix(".json").exists():
            meta = json.loads(cache.with_suffix(".json").read_text())
            z = np.load(cache.with_suffix(".npz"))
            self.psf = {k: z[k] for k in z.files}
            self.noise, self.psf_info = meta["noise"], meta["psf_info"]
        else:
            rng = np.random.default_rng(20261213)
            self.psf, self.psf_info, self.noise = {}, {}, {}
            arrs = {b: (self.cell.img[b], self.cell.err[b]) for b in self.bands}
            arrs["stack"] = (self.cell.stack, self.cell.stack_err)
            for b, (a, e) in arrs.items():
                p, n = build_psf(self.cell, self.cat, a)
                if p is None:
                    g = C.measure_psf(self.cell, self.cat, {b: a})[b]["fwhm_as"] or 0.25
                    p, kind = gauss_psf(g), "gaussian"
                else:
                    kind = "empirical"
                self.psf[b] = p
                self.psf_info[b] = {"kind": kind, "n_stars": n, "fwhm_as": psf_fwhm(p)}
                self.noise[b] = noise_calib(a, e, rng)
            if cache is not None:
                np.savez(cache.with_suffix(".npz"), **self.psf)
                cache.with_suffix(".json").write_text(json.dumps({"noise": self.noise, "psf_info": self.psf_info}))
        if psf_mode == "gaussian":
            for b in list(self.psf):
                self.psf[b] = gauss_psf(self.psf_info[b]["fwhm_as"])
        self.load_seconds = time.time() - t0


# ============================================================================ profiles and convolution
def sersic_bn(n):
    return 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n * n)


class Conv:
    """FFT convolution with cached kernel transforms (one per band and domain shape)."""

    def __init__(self, psfs, shape):
        k = next(iter(psfs.values())).shape[0]
        self.shape = shape
        self.pshape = tuple(sfft.next_fast_len(s + k - 1, real=True) for s in shape)
        self.off = k // 2
        self.K = {}
        for b, p in psfs.items():
            self.K[b] = sfft.rfft2(p, self.pshape)

    def __call__(self, img, b):
        F = sfft.rfft2(img, self.pshape)
        out = sfft.irfft2(F * self.K[b], self.pshape)
        o = self.off
        return out[o:o + self.shape[0], o:o + self.shape[1]]


# ============================================================================ host data
class HostData:
    """Cutouts, noise and masks for one host. Arrays are on the model domain (fit box + margin)."""

    def __init__(self, ctx, x, y, inject=None):
        cl = ctx.cell
        self.ok = False
        self.ctx = ctx
        B = int(np.ceil(RFIT_AS / PIX))
        self.B = B
        D = B + MARGIN
        cut = {}
        err = {}
        for b in ctx.bands:
            c, cen = cl.cutout(cl.img[b], x, y, HALF)
            e, _ = cl.cutout(cl.err[b], x, y, HALF)
            if c is None:
                self.status = "edge"
                return
            c = c.astype(np.float64)
            if inject is not None and b in inject:
                c = c + inject[b]
            cut[b], err[b] = c, e.astype(np.float64)
        s, cen = cl.cutout(cl.stack, x, y, HALF)
        se, _ = cl.cutout(cl.stack_err, x, y, HALF)
        s = s.astype(np.float64)
        if inject is not None:                       # inverse-variance stack of the injected bands, as cell.Cell does
            num = np.zeros_like(s)
            den = np.zeros_like(s)
            for b in C.DETECT:
                if b in inject:
                    w = np.where(np.isfinite(err[b]) & (err[b] > 0), 1.0 / np.maximum(err[b], 1e-12) ** 2, 0)
                    num += w * inject[b]
                    den += w
            s = s + np.where(den > 0, num / np.maximum(den, 1e-30), 0)
        cut["stack"], err["stack"] = s, se.astype(np.float64)
        self.cen_cut = cen
        n = 2 * HALF + 1
        yy, xx = np.mgrid[0:n, 0:n]
        Rcut = np.hypot(xx - cen[0], yy - cen[1]) * PIX
        # local background per band: clipped median beyond 4.5" with sources (>3 sigma) excluded
        self.bg0 = {}
        for b, c in cut.items():
            v = c[(Rcut > 4.5) & np.isfinite(c)]
            for _ in range(5):
                m = np.median(v)
                sd = 1.4826 * np.median(np.abs(v - m))
                v = v[(v < m + 2.5 * sd) & (v > m - 4 * sd)]
            self.bg0[b] = float(np.median(v))
        i0 = HALF - D
        sl = (slice(i0, i0 + 2 * D + 1), slice(i0, i0 + 2 * D + 1))
        self.shape = (2 * D + 1, 2 * D + 1)
        self.xc0, self.yc0 = cen[0] - i0, cen[1] - i0     # host catalogue centre in domain pixels
        self.D, self.E, self.valid = {}, {}, {}
        for b in cut:
            d = cut[b][sl] - self.bg0[b]
            e = err[b][sl]
            v = np.isfinite(d) & np.isfinite(e) & (e > 0)
            self.valid[b] = v
            self.D[b] = np.where(v, d, 0.0)
            nz = ctx.noise[b]
            self.E[b] = np.where(v, e * nz["s"], np.inf)
        dy, dx = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        self.X = (dx - self.xc0) * PIX       # arcsec relative to catalogue centre
        self.Y = (dy - self.yc0) * PIX
        R = np.hypot(self.X, self.Y)
        self.R = R
        inbox = np.zeros(self.shape, bool)
        inbox[MARGIN:-MARGIN, MARGIN:-MARGIN] = True
        self.region = inbox & (R <= RFIT_AS)
        allv = np.logical_and.reduce([self.valid[b] for b in cut])
        if (self.region & ~allv).sum() > 0.1 * self.region.sum():
            self.status = "edge_or_gap"
            return
        self.allvalid = allv
        self.ext = np.zeros(self.shape, bool)       # external-source mask, set after the host fit
        self.conv = Conv(ctx.psf, self.shape)
        o = OS_LENS
        g = (np.arange(self.shape[0] * o) + 0.5) / o - 0.5
        self.X2 = (g[None, :] - self.xc0) * PIX
        self.Y2 = (g[:, None] - self.yc0) * PIX
        self.X2, self.Y2 = np.broadcast_to(self.X2, (len(g), len(g))).copy(), np.broadcast_to(self.Y2, (len(g), len(g))).copy()
        # central 9x9 px oversampled x5 for the Sersic core
        k, os5 = 4, 5
        ic = int(round(self.yc0)), int(round(self.xc0))
        self.core_sl = (slice(ic[0] - k, ic[0] + k + 1), slice(ic[1] - k, ic[1] + k + 1))
        sub = (np.arange((2 * k + 1) * os5) + 0.5) / os5 - 0.5
        self.CX = (ic[1] - k + sub[None, :] - self.xc0) * PIX + 0 * sub[:, None]
        self.CY = (ic[0] - k + sub[:, None] - self.yc0) * PIX + 0 * sub[None, :]
        self.core_os = os5
        self.ok = True
        self.status = "ok"

    def fitmask(self, extra=None):
        m = self.region & self.allvalid & ~self.ext & (self.R >= RCORE_AS)
        if extra is not None:
            m &= ~extra
        return m


# ============================================================================ model
HOST_NAMES = ["dx", "dy", "lre1", "n1", "q1", "phi1", "lre2", "q2", "phi2"]
LENS_NAMES = ["theta_e", "qm", "phim", "g1", "g2", "bx", "by", "lrs", "qs", "phis", "lx", "ly"]
BLOB_NAMES = ["x0", "y0", "lrs", "qs", "phis"]
B_EXP = sersic_bn(1.0)
# components after the host: lens model = lensed source + one nuisance blob (a neighbour);
# alternative = two unlensed blobs. Both have the same nuisance freedom; the lens adds 5 mass parameters.
COMPS = {"host": [], "lens": ["lens", "blob"], "alt": ["blob", "blob"]}
NPAR = {"lens": 12, "blob": 5}    # lens: 10 SIE/shear/source + lens centre (lx, ly), absolute, +-1 px
CEN_TOL = PIX              # D6: host and lens centres bounded within +-1 px of the catalogue start
HOST_LO = [-CEN_TOL, -CEN_TOL, np.log(0.02), 0.5, 0.2, -np.pi, np.log(0.05), 0.2, -np.pi]
HOST_HI = [CEN_TOL, CEN_TOL, np.log(6.0), 8.0, 1.0, 2 * np.pi, np.log(10.0), 1.0, 2 * np.pi]
LENS_LO = [0.15, 0.3, -np.pi, -0.15, -0.15, -3.0, -3.0, np.log(0.03), 0.15, -np.pi, -CEN_TOL, -CEN_TOL]
LENS_HI = [3.3, 0.999, 2 * np.pi, 0.15, 0.15, 3.0, 3.0, np.log(1.0), 1.0, 2 * np.pi, CEN_TOL, CEN_TOL]
BLOB_LO = [-RFIT_AS - 0.5, -RFIT_AS - 0.5, np.log(0.015), 0.1, -np.pi]
BLOB_HI = [RFIT_AS + 0.5, RFIT_AS + 0.5, np.log(1.5), 1.0, 2 * np.pi]


def _bounds(kind, host_fixed=False):
    """Bounds of the free vector. Host shape free: host (9) + components. Host shape fixed (stages 2-3): components
    + host centre (hx, hy) at the end, so the host centre stays free in both models (D6)."""
    lo, hi = ([], []) if host_fixed else (list(HOST_LO), list(HOST_HI))
    for c in COMPS[kind]:
        lo += LENS_LO if c == "lens" else BLOB_LO
        hi += LENS_HI if c == "lens" else BLOB_HI
    if host_fixed:
        lo += [-CEN_TOL, -CEN_TOL]
        hi += [CEN_TOL, CEN_TOL]
    return np.array(lo), np.array(hi)


def _ell_r(X, Y, x0, y0, q, phi):
    c, s = np.cos(phi), np.sin(phi)
    u = (X - x0) * c + (Y - y0) * s
    v = (-(X - x0) * s + (Y - y0) * c) / q
    return np.sqrt(u * u + v * v)


class Model:
    """kind: 'host' | 'lens' | 'alt'. bands: tuple of band names fitted jointly (or ('stack',)).

    Parameter vector: host (9) then, per component in COMPS[kind], its parameters. Every component has a
    per-band linear amplitude >= 0; the background per band is a free linear constant."""

    def __init__(self, hd, kind, bands, mask, host_fixed=None, os=OS_LENS):
        self.hd, self.kind, self.bands = hd, kind, tuple(bands)
        self.os = os
        self.mask = mask
        self.host_fixed = host_fixed           # if given, host shape params are fixed (centre stays free, last 2 params)
        self.idx = np.nonzero(mask.ravel())[0]
        self.W, self.Dv, self.Nb = {}, {}, {}
        self._hc = (None, None)
        self._cc = [(None, None) for _ in COMPS[kind]]
        self.nfev = 0

    def set_weights(self, host_model):
        """Pixel variance = (s*err)^2 + (EPS * host model)^2, divided by the band's correlated-noise factor."""
        for b in self.bands:
            e = self.hd.E[b].ravel()[self.idx]
            hm = host_model[b].ravel()[self.idx] if host_model is not None else 0.0
            f = self.hd.ctx.noise[b]["f"]
            self.W[b] = 1.0 / np.sqrt((e * e + (EPS * hm) ** 2) * f)
            self.Dv[b] = self.hd.D[b].ravel()[self.idx]
            self.Nb[b] = self.idx.size / f

    # ---------------------------------------------------------------- templates
    def host_templates(self, hp):
        key = tuple(np.round(hp, 12))
        if self._hc[0] == key:
            return self._hc[1]
        hd = self.hd
        dx, dy, lre1, n1, q1, phi1, lre2, q2, phi2 = hp
        out = []
        for (lre, n, q, phi) in ((lre1, n1, q1, phi1), (lre2, 1.0, q2, phi2)):
            re = np.exp(lre)
            bn = sersic_bn(n)
            r = _ell_r(hd.X, hd.Y, dx, dy, q, phi)
            img = np.exp(-bn * ((r / re) ** (1.0 / n) - 1.0))
            rc = _ell_r(hd.CX, hd.CY, dx, dy, q, phi)
            ic = np.exp(-bn * ((rc / re) ** (1.0 / n) - 1.0))
            o = hd.core_os
            k = ic.shape[0] // o
            img[hd.core_sl] = ic.reshape(k, o, k, o).mean(axis=(1, 3))
            s = img.sum()
            out.append(img / s if s > 0 else img)
        conv = {b: [hd.conv(t, b) for t in out] for b in self.bands}
        res = (out, conv)
        self._hc = (key, res)
        return res

    def _grid(self):
        return (self.hd.X2, self.hd.Y2) if self.os == 2 else (self.hd.X, self.hd.Y)

    def lensed(self, lp, dx, dy):
        """Unconvolved lensed source (native pixels, unit sum) for lens params lp with lens centre (dx, dy)."""
        hd = self.hd
        te, qm, phim, g1, g2, bx, by, lrs, qs, phis = lp
        X2, Y2 = self._grid()
        tx, ty = X2 - dx, Y2 - dy
        ax, ay = LM.sie_alpha(tx, ty, te, qm, phim)
        sx = tx - ax - (g1 * tx + g2 * ty)
        sy = ty - ay - (g2 * tx - g1 * ty)
        r = _ell_r(sx, sy, bx, by, qs, phis)
        img = np.exp(-B_EXP * (r / np.exp(lrs) - 1.0))
        o = self.os
        ny, nx = hd.shape
        img = img.reshape(ny, o, nx, o).mean(axis=(1, 3))
        s = img.sum()
        return img / s if s > 0 else img

    def blob(self, ap):
        hd = self.hd
        x0, y0, lrs, qs, phis = ap
        X2, Y2 = self._grid()
        r = _ell_r(X2, Y2, x0, y0, qs, phis)
        img = np.exp(-B_EXP * (r / np.exp(lrs) - 1.0))
        o = self.os
        ny, nx = hd.shape
        img = img.reshape(ny, o, nx, o).mean(axis=(1, 3))
        s = img.sum()
        return img / s if s > 0 else img

    def comp_templates(self, j, cp, dx=None, dy=None):
        kind = COMPS[self.kind][j]
        key = tuple(np.round(cp, 12))
        if self._cc[j][0] == key:
            return self._cc[j][1]
        u = self.lensed(cp[:10], cp[10], cp[11]) if kind == "lens" else self.blob(cp)
        conv = {b: self.hd.conv(u, b) for b in self.bands}
        res = (u, conv)
        self._cc[j] = (key, res)
        return res

    def split(self, p):
        p = np.asarray(p, float)
        if self.host_fixed is not None:
            hp = np.array(self.host_fixed, float)
            hp[0], hp[1] = p[-2], p[-1]
            rest = p[:-2]
        else:
            hp, rest = p[:9], p[9:]
        cps, k = [], 0
        for c in COMPS[self.kind]:
            cps.append(rest[k:k + NPAR[c]])
            k += NPAR[c]
        return hp, cps

    # ---------------------------------------------------------------- linear solve + residual
    def solve(self, p, full=False):
        hp, cps = self.split(p)
        _, hconv = self.host_templates(hp)
        cconv = [self.comp_templates(j, cp, hp[0], hp[1])[1] for j, cp in enumerate(cps)]
        out, amps = [], {}
        for b in self.bands:
            cols = [hconv[b][0].ravel()[self.idx], hconv[b][1].ravel()[self.idx]]
            cols += [cc[b].ravel()[self.idx] for cc in cconv]
            A = np.stack(cols + [np.ones(self.idx.size)], 1)
            w = self.W[b]
            Aw = A * w[:, None]
            dw = self.Dv[b] * w
            c = nonneg_lsq(Aw, dw)
            out.append(dw - Aw @ c)
            amps[b] = c                     # [host1, host2, comp..., bg]
        if full:
            return np.concatenate(out), amps
        return np.concatenate(out)

    def resid(self, p):
        self.nfev += 1
        return self.solve(p)

    def images(self, p, amps, bands=None):
        """Per-band full-domain model pieces: host, src (first component: the lensed source or blob A),
        nuis (second component), background."""
        hp, cps = self.split(p)
        _, hconv = self.host_templates(hp)
        cconv = [self.comp_templates(j, cp, hp[0], hp[1])[1] for j, cp in enumerate(cps)]
        res = {}
        for b in (bands or self.bands):
            c = amps[b]
            host = c[0] * hconv[b][0] + c[1] * hconv[b][1]
            src = c[2] * cconv[0][b] if len(cconv) > 0 else np.zeros_like(host)
            nuis = c[3] * cconv[1][b] if len(cconv) > 1 else np.zeros_like(host)
            res[b] = {"host": host, "src": src, "nuis": nuis, "bg": c[-1]}
        return res

    def fit(self, p0, max_nfev):
        lo, hi = _bounds(self.kind, self.host_fixed is not None)
        p0 = np.clip(np.asarray(p0, float), lo + 1e-9, hi - 1e-9)
        r = least_squares(self.resid, p0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=max_nfev,
                          diff_step=1e-3)
        return r


def nonneg_lsq(Aw, dw):
    """Least squares with all columns but the last (background) constrained >= 0, via normal equations and an
    exhaustive active-set search over the (at most 3) constrained columns."""
    k = Aw.shape[1]
    sc = np.sqrt((Aw ** 2).sum(0)) + 1e-30
    An = Aw / sc
    G = An.T @ An
    h = An.T @ dw
    best = None
    for mask in range(2 ** (k - 1)):
        act = [j for j in range(k - 1) if not (mask >> j) & 1] + [k - 1]
        Gs = G[np.ix_(act, act)]
        try:
            cs = np.linalg.solve(Gs + 1e-12 * np.eye(len(act)), h[act])
        except np.linalg.LinAlgError:
            continue
        if (cs[:-1] < 0).any():
            continue
        val = -2 * cs @ h[act] + cs @ Gs @ cs
        if best is None or val < best[0]:
            best = (val, act, cs)
        if mask == 0:
            break
    c = np.zeros(k)
    if best is not None:
        c[best[1]] = best[2]
    return c / sc


def chi2(r):
    return float(np.dot(r, r))


def n_eff(m):
    return float(sum(m.Nb.values()))


# ============================================================================ host-only stage and screening
HOST_JITTER = ((0.3, 0.2), (-0.3, 0.2), (0.0, -0.35))    # px; stage-1 centre starts (D6)


def host_start(hd):
    st = hd.D["stack"]
    q, pa = moments_q(st, hd.region & hd.allvalid, hd.xc0, hd.yc0, 1.5 / PIX)
    return np.array([0.0, 0.0, np.log(0.6), 3.0, max(q, 0.2), pa, np.log(1.5), max(q, 0.2), pa])


def moments_q(img, mask, cx, cy, rmax_px):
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


def snr_map(hd, res, host, band="stack", sig_px=1.0):
    """Smoothed residual S/N from the noise model: sm_ratio * sqrt((s*err)^2 + (EPS*host)^2), where sm_ratio is the
    cell's measured ratio of smoothed-sky to pixel-sky scatter (it carries the correlated noise)."""
    sm = ndimage.gaussian_filter(np.where(hd.allvalid, res, 0.0), sig_px)
    e = np.where(np.isfinite(hd.E[band]), hd.E[band], 1e30)
    smr = hd.ctx.noise[band].get("sm_ratio", 0.5)
    return sm / (smr * np.sqrt(e ** 2 + (EPS * host) ** 2))


def stage_host(hd):
    """Host-only double-Sersic fit on the detection stack with iterative positive clipping (arcs, neighbours)."""
    clip = np.zeros(hd.shape, bool)
    p = host_start(hd)
    m = None
    for it in range(3):
        m = Model(hd, "host", ("stack",), hd.fitmask(clip))
        m.set_weights(None)
        if it == 0:
            # D6: multi-start over the host centre (an exactly centred start can stall the optimiser at the start)
            best = None
            for jx, jy in HOST_JITTER:
                q0 = np.array(p, float)
                q0[0], q0[1] = jx * PIX, jy * PIX
                rr = m.fit(q0, max_nfev=50)
                if best is None or chi2(rr.fun) < chi2(best.fun):
                    best = rr
            r = best
        else:
            r = m.fit(p, max_nfev=20)
        p = r.x
        _, amps = m.solve(p, full=True)
        im = m.images(p, amps)["stack"]
        res = hd.D["stack"] - im["host"] - im["bg"]
        snr = snr_map(hd, res, im["host"])
        new = ndimage.binary_dilation((snr > 3.0) & (hd.R > 0.25), iterations=2)
        if it > 0 and (new == clip).all():
            break
        clip = new
    # external sources: residual segments whose S/N-weighted centroid lies beyond RFIT-0.3" (light centred outside
    # the lens region: neighbours). Segments centred inside are kept even if their wings reach the edge.
    lab, n = ndimage.label(snr > 3.0)
    ext = np.zeros(hd.shape, bool)
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        seg = lab[sl] == k
        w = snr[sl][seg]
        xm, ym = (w * hd.X[sl][seg]).sum() / w.sum(), (w * hd.Y[sl][seg]).sum() / w.sum()
        if np.hypot(xm, ym) > RFIT_AS - 0.3:
            ext[sl] |= seg
    hd.ext = ndimage.binary_dilation(ext, iterations=2)
    return p, im, res, snr


def segments(hd, res, snr, host, thresh=2.5, rmin=0.3, rmax=3.2):
    """Residual segments in the lens annulus; aperture S/N with the correlated-noise factor and the EPS host term."""
    lab, n = ndimage.label((snr > thresh) & hd.region & ~hd.ext)
    f = hd.ctx.noise["stack"]["f"]
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        seg = lab[sl] == k
        if seg.sum() < 6:
            continue
        Xs, Ys = hd.X[sl][seg], hd.Y[sl][seg]
        w = np.clip(res[sl][seg], 0, None)
        if w.sum() <= 0:
            continue
        # radius = flux-weighted mean pixel radius (robust for rings, whose centroid sits at the centre);
        # position = the segment's peak pixel (used for start values)
        Rm = float((w * np.hypot(Xs, Ys)).sum() / w.sum())
        if not (rmin <= Rm <= rmax):
            continue
        ipk = int(np.argmax(res[sl][seg]))
        mx, my = float(Xs[ipk]), float(Ys[ipk])
        e = hd.E["stack"][sl][seg]
        h = host[sl][seg]
        sn = float(res[sl][seg].sum() / np.sqrt(f * (e ** 2 + (EPS * h) ** 2).sum()))
        cxx = (w * (Xs - mx) ** 2).sum() / w.sum()
        cyy = (w * (Ys - my) ** 2).sum() / w.sum()
        ys, xs = np.nonzero(seg)
        out.append({"x": float(mx), "y": float(my), "R": Rm, "sn": sn, "npix": int(seg.sum()),
                    "size": float(np.sqrt(max(cxx + cyy, 1e-4))),
                    "_pix": (ys + sl[0].start, xs + sl[1].start), "_w": np.clip(res[sl][seg], 0, None)})
    return sorted(out, key=lambda s: -s["sn"])


# ============================================================================ stages 2-3: lens and alt
def blob_start(seg):
    th = np.arctan2(seg["y"], seg["x"])
    return [seg["x"], seg["y"], np.log(max(0.05, min(0.6, seg["size"]))), 0.5, th + np.pi / 2]


def lens_start(seg, phi_host, fe, fb):
    th = np.arctan2(seg["y"], seg["x"])
    R = seg["R"]
    b = fb * R * np.array([np.cos(th), np.sin(th)])
    return [max(0.2, fe * R), 0.8, phi_host, 0.0, 0.0, b[0], b[1], np.log(0.08), 0.7, th + np.pi / 2]


def grid_lens_starts(hd, hp, targets, nuis, base_mask, hm_stack, n_keep=3):
    """Coarse grid over theta_E (12 values, 0.3-3.0") x q (0.5, 0.75, 0.95) x PA (host + 0/45/90/135 deg): the source position
    and size come from back-projecting each target segment's pixels through the trial lens, so every trial
    reproduces the bright feature and chi^2 judges the predicted counter-images. Returns the n_keep best starts."""
    m = Model(hd, "lens", ("stack",), base_mask, host_fixed=hp, os=1)
    m.set_weights(hm_stack)
    cands = []
    for tg, nu in zip(targets, nuis):
        ys, xs = tg["_pix"]
        w = tg["_w"]
        tx, ty = hd.X[ys, xs] - hp[0], hd.Y[ys, xs] - hp[1]
        for te in np.geomspace(0.3, 3.0, 12):
            for qm in (0.5, 0.75, 0.95):
                for phim in hp[5] + np.radians([0, 45, 90, 135]):
                    ax, ay = LM.sie_alpha(tx, ty, te, qm, phim)
                    bx, by = tx - ax, ty - ay
                    bxm, bym = (w * bx).sum() / w.sum(), (w * by).sum() / w.sum()
                    sd = np.sqrt((w * ((bx - bxm) ** 2 + (by - bym) ** 2)).sum() / w.sum() / 2)
                    p = ([te, qm, phim, 0.0, 0.0, bxm, bym, np.log(np.clip(sd, 0.04, 0.8)), 0.8, 0.0, hp[0], hp[1]]
                         + list(nu) + [hp[0], hp[1]])
                    cands.append((chi2(m.resid(p)), p))
    cands.sort(key=lambda t: t[0])
    out = []
    for c, p in cands:
        if all(abs(p[0] - q[0]) > 0.15 * p[0] for q in out):
            out.append(p)
        if len(out) >= n_keep:
            break
    return out


def fit_pair(hd, hp, host_im, segs, bands, polish_nfev=15, stage2_nfev=25):
    """Stage 2 (stack, host shape fixed, multi-start) then stage 3 (all five bands jointly: host per-band amplitudes,
    lens, source and nuisance; host shape fixed at the clipped stage-1 fit) for the lens and alt models.

    Alt starts: blobs on the top segments. Lens starts: the best 3 of a back-projection grid (grid_lens_starts)
    plus two 'nested' starts from the best alt solution (theta_E at its lower bound, source = one alt blob,
    nuisance = the other), so the lens model can always reproduce the alt model."""
    base_mask = hd.fitmask()
    hm_stack = {"stack": host_im["host"]}
    s1 = segs[0]
    s2 = segs[1] if len(segs) > 1 else dict(s1, x=-s1["x"], y=-s1["y"])
    out = {}

    def run(kind, starts):
        best = None
        for st in starts:
            m = Model(hd, kind, ("stack",), base_mask, host_fixed=hp, os=1)
            m.set_weights(hm_stack)
            r = m.fit(st, max_nfev=stage2_nfev)
            c = chi2(r.fun)
            if best is None or c < best[0]:
                best = (c, r.x)
        return best

    hc = [hp[0], hp[1]]                     # host centre start (free in both models, D6)
    alt_st = [blob_start(s1) + blob_start(s2) + hc]
    if len(segs) > 2:
        alt_st.append(blob_start(s1) + blob_start(segs[2]) + hc)
    ba = run("alt", alt_st)
    out["alt"] = {"stage2_chi2": ba[0], "stage2_x": ba[1]}
    A, B = list(ba[1][:5]), list(ba[1][5:10])
    targets = [s1] + ([segs[1]] if len(segs) > 1 else [])
    nuis = [blob_start(s2), blob_start(s1)][:len(targets)]
    lens_st = grid_lens_starts(hd, hp, targets, nuis, base_mask, hm_stack)
    lens_st += [[0.15, 0.8, hp[5], 0.0, 0.0] + A + hc + B + hc, [0.15, 0.8, hp[5], 0.0, 0.0] + B + hc + A + hc]
    bl = run("lens", lens_st)
    out["lens"] = {"stage2_chi2": bl[0], "stage2_x": bl[1]}
    # symmetric effort: the alt model also starts from the best lens solution (its brightest image as blob A,
    # the lens nuisance as blob B), so neither model wins by better optimisation alone
    ml = Model(hd, "lens", ("stack",), base_mask, host_fixed=hp, os=1)
    u = ml.lensed(bl[1][:10], bl[1][10], bl[1][11])
    comps = image_components(u)
    if comps:
        cm = comps[0][1]
        w = u[cm]
        xm, ym = (w * hd.X[cm]).sum() / w.sum(), (w * hd.Y[cm]).sum() / w.sum()
        sz = np.sqrt((w * ((hd.X[cm] - xm) ** 2 + (hd.Y[cm] - ym) ** 2)).sum() / w.sum())
        ba2 = run("alt", [[xm, ym, np.log(np.clip(sz, 0.03, 1.0)), 0.5, np.arctan2(ym, xm) + np.pi / 2]
                          + list(bl[1][12:17]) + list(bl[1][-2:])])
        if ba2[0] < out["alt"]["stage2_chi2"]:
            out["alt"] = {"stage2_chi2": ba2[0], "stage2_x": ba2[1]}
    hmods = host_band_models(hd, hp, bands, base_mask)
    for kind in ("lens", "alt"):
        m = Model(hd, kind, bands, base_mask, host_fixed=hp, os=OS_LENS)
        m.set_weights(hmods)
        r = m.fit(out[kind]["stage2_x"], max_nfev=polish_nfev)
        rfull, amps = m.solve(r.x, full=True)
        hpf, _ = m.split(r.x)
        out[kind].update({"model": m, "x": r.x, "xfull": np.r_[hpf, r.x[:-2]], "chi2": chi2(rfull), "amps": amps,
                          "jac": r.jac, "n_eff": n_eff(m), "nfev": m.nfev})
    return out, hmods


def host_band_models(hd, hp, bands, mask):
    """Host-only per-band amplitudes at the stage-1 shape: used for the EPS variance term (held fixed)."""
    m = Model(hd, "host", bands, mask)
    m.set_weights(None)
    _, amps = m.solve(hp, full=True)
    ims = m.images(hp, amps)
    return {b: ims[b]["host"] for b in bands}


# ============================================================================ physical checks
def image_components(u, frac_peak=0.1, min_frac=0.03):
    """Image components of the unconvolved lensed source: connected regions > frac_peak x peak with >= min_frac of flux."""
    if u.max() <= 0:
        return []
    lab, n = ndimage.label(u > frac_peak * u.max(), structure=np.ones((3, 3)))
    tot = u.sum()
    comps = []
    for k in range(1, n + 1):
        m = lab == k
        fl = u[m].sum()
        if fl >= min_frac * tot:
            comps.append((fl, m))
    comps.sort(key=lambda t: -t[0])
    return comps


def az_extent(hd, m, w, cx, cy):
    th = np.arctan2(hd.Y[m] - cy, hd.X[m] - cx)
    ww = w[m]
    c, s = (ww * np.cos(th)).sum(), (ww * np.sin(th)).sum()
    th0 = np.arctan2(s, c)
    d = np.angle(np.exp(1j * (th - th0)))
    return float(np.degrees(np.ptp(d))) if d.size else 0.0


def aperture_stats(hd, ap, resid_bands, sigma_rot_source, cx, cy, avoid, bands):
    """Per-band aperture sums with noise = max(statistical incl. correlated-noise factor, rotated-aperture null scatter).

    resid_bands: band -> image whose aperture sum is the measured flux (data - host - bg [- other images]).
    sigma_rot_source: band -> image used for the 23 rotated null apertures (full model residual).
    Returns dict band -> (sum, sigma, null_median, n_null)."""
    ys, xs = np.nonzero(ap)
    out = {}
    X, Y = (xs - (hd.xc0 + cx / PIX)), (ys - (hd.yc0 + cy / PIX))
    rots = []
    for k in range(1, 24):
        a = np.radians(15 * k)
        xr = np.round(hd.xc0 + cx / PIX + X * np.cos(a) - Y * np.sin(a)).astype(int)
        yr = np.round(hd.yc0 + cy / PIX + X * np.sin(a) + Y * np.cos(a)).astype(int)
        if xr.min() < 0 or yr.min() < 0 or xr.max() >= hd.shape[1] or yr.max() >= hd.shape[0]:
            continue
        if avoid[yr, xr].any() or not hd.allvalid[yr, xr].all():
            continue
        rots.append((yr, xr))
    for b in bands:
        e = hd.E[b][ap]
        stat = float(np.sqrt(hd.ctx.noise[b]["f"] * (e ** 2).sum()))
        s = float(resid_bands[b][ap].sum())
        if len(rots) >= 4:
            sums = np.array([sigma_rot_source[b][yr, xr].sum() for yr, xr in rots])
            med = float(np.median(sums))
            sd = float(1.4826 * np.median(np.abs(sums - med)))
            out[b] = (s, max(stat, sd), med, len(rots))
        else:
            out[b] = (s, NULL_INFLATE * stat, 0.0, len(rots))     # D7: inflated statistical noise without nulls
    return out


NULL_INFLATE = 1.5          # D7: sigma = 1.5 x statistical (incl. f) when < 4 rotated null apertures fit
LLR_MIN_PRED = 3.0          # D7: predicted counter-image S/N below this is untestable (LLR 0, neutral)
LLR_FRAC_SYS = 0.2          # D7: fractional model systematic on the predicted counter-image S/N
LLR_C = 5.0                 # D7: confirmation threshold on the (median) counter-image log-likelihood ratio


def counter_llr(P, O, sig_cov):
    """D7 graded counter-image test, in matched-filter S/N units.
    Lens: O ~ N(P, 1 + sig_P^2), sig_P^2 = sig_cov^2 + (LLR_FRAC_SYS P)^2; no counter-image: O ~ N(0, 1).
    Returns ln L(lens) - ln L(none); 0 (neutral) when P < LLR_MIN_PRED."""
    if not (np.isfinite(P) and np.isfinite(O)) or P < LLR_MIN_PRED:
        return 0.0, float("nan")
    v = 1.0 + sig_cov ** 2 + (LLR_FRAC_SYS * P) ** 2
    return float(0.5 * O * O - 0.5 * (O - P) ** 2 / v - 0.5 * np.log(v)), float(np.sqrt(v - 1.0))


def colour_t(Fa1, sa1, Fa2, sa2, Fb1, sb1, Fb2, sb2):
    """Significance of a flux-ratio (colour) difference between pieces a and b, in linear flux space."""
    num = Fa1 * Fb2 - Fb1 * Fa2
    den = np.sqrt(Fb2 ** 2 * sa1 ** 2 + Fa2 ** 2 * sb1 ** 2 + Fa1 ** 2 * sb2 ** 2 + Fb1 ** 2 * sa2 ** 2)
    return float(num / max(den, 1e-30))


def checks(hd, fit, bands, polish_nfev=8):
    """Counter-image, colour-consistency and curvature/tangential checks for the best lens fit."""
    m = fit["lens"]["model"]
    p = fit["lens"]["x"]
    amps = fit["lens"]["amps"]
    hp, cps = m.split(p)
    sp = cps[0]
    cx, cy = sp[10], sp[11]                 # lens centre (D6: free, may differ from the host centre)
    u = m.lensed(sp[:10], cx, cy)
    comps = image_components(u)
    res = {"n_images": len(comps)}
    if not comps:
        res.update(multiply_imaged=False, counter={"result": "NOT_TESTABLE", "why": "no image", "llr": 0.0},
                   colour={"result": "NOT_TESTABLE"}, curvature={"result": "UNINFORMATIVE"},
                   tangential={"result": "UNINFORMATIVE"})
        return res
    ims = m.images(p, amps)
    hostres = {b: hd.D[b] - ims[b]["host"] - ims[b]["bg"] - ims[b]["nuis"] for b in bands}
    fullres = {b: hostres[b] - ims[b]["src"] for b in bands}
    # convolved per-component templates (unit source amplitude) per band
    comp_conv = []
    for fl, cm in comps:
        uc = np.where(ndimage.binary_dilation(cm, iterations=1), u, 0.0)
        comp_conv.append({b: amps[b][2] * hd.conv(uc, b) for b in bands})
    wb = {b: 1.0 / np.median(hd.E[b][hd.region & hd.allvalid]) ** 2 for b in bands}

    def det_img(d):
        return sum(d[b] * wb[b] for b in bands)

    imgmask = np.zeros(hd.shape, bool)
    apers = []
    for cc in comp_conv:
        dimg = det_img(cc)
        ap = (dimg > 0.2 * dimg.max()) & hd.allvalid if dimg.max() > 0 else np.zeros(hd.shape, bool)
        apers.append(ap)
        imgmask |= ap
    avoid = ndimage.binary_dilation(imgmask, iterations=3) | hd.ext
    # ---------------- primary image geometry (model) and multiplicity
    w_u = u
    ext_model = az_extent(hd, comps[0][1], w_u, cx, cy)
    res["primary_extent_model_deg"] = ext_model
    res["multiply_imaged"] = bool(len(comps) >= 2 or ext_model >= 120.0)
    # ---------------- per-image observed photometry (data - host - bg - other images)
    phot = []
    for i, ap in enumerate(apers):
        if not ap.any():
            phot.append(None)
            continue
        others = {b: sum(comp_conv[j][b] for j in range(len(comps)) if j != i) if len(comps) > 1 else 0.0
                  for b in bands}
        rb = {b: hostres[b] - others[b] for b in bands}
        st = aperture_stats(hd, ap, rb, fullres, cx, cy, avoid, bands)
        # host-model systematic in the aperture (same EPS as the fit variance), added in quadrature
        st = {b: (v[0], float(np.hypot(v[1], EPS * ims[b]["host"][ap].sum())), v[2], v[3]) for b, v in st.items()}
        pred = {b: float(comp_conv[i][b][ap].sum()) for b in bands}
        sn_obs = np.sqrt(sum(max(st[b][0] - st[b][2], 0) ** 2 / st[b][1] ** 2 for b in bands))
        phot.append({"stats": st, "pred": pred, "sn_obs_any": float(sn_obs)})
    res["images"] = [{"flux_frac": float(fl / sum(c[0] for c in comps)),
                      "R": float(np.hypot(*(np.array([(hd.X[cm] * u[cm]).sum(), (hd.Y[cm] * u[cm]).sum()]) / u[cm].sum()
                                             - np.array([cx, cy])))),
                      "sn_obs": (phot[i] or {}).get("sn_obs_any")} for i, (fl, cm) in enumerate(comps)]
    # ---------------- counter-image: true prediction from a refit with the counter-image aperture masked
    if len(comps) >= 2 and apers[1].any():
        cap = apers[1]
        mm = Model(hd, "lens", bands, hd.fitmask(ndimage.binary_dilation(cap, iterations=2)), host_fixed=hp)
        mm.set_weights({b: m_host for b, m_host in ((b, fit["hmods"][b]) for b in bands)})
        r2 = mm.fit(p, max_nfev=polish_nfev)
        _, a2 = mm.solve(r2.x, full=True)
        im2 = mm.images(r2.x, a2)
        hp2, cps2 = mm.split(r2.x)
        sp2 = cps2[0]
        u2 = mm.lensed(sp2[:10], sp2[10], sp2[11])
        comps2 = image_components(u2)
        # predicted counter-image flux in the aperture, excluding the primary image's leakage
        prim2 = comps2[0][1] if comps2 else np.zeros(hd.shape, bool)
        u2c = np.where(ndimage.binary_dilation(prim2, iterations=1), 0.0, u2)
        P = {b: float(a2[b][2] * hd.conv(u2c, b)[cap].sum()) for b in bands}
        prim_leak = {b: a2[b][2] * hd.conv(u2 - u2c, b) for b in bands}
        obs_img = {b: hd.D[b] - im2[b]["host"] - im2[b]["bg"] - im2[b]["nuis"] - prim_leak[b] for b in bands}
        full2 = {b: hd.D[b] - im2[b]["host"] - im2[b]["bg"] - im2[b]["nuis"] - im2[b]["src"] for b in bands}
        st = aperture_stats(hd, cap, obs_img, full2, sp2[10], sp2[11], avoid, bands)
        nnull = min(v[3] for v in st.values())
        sig = {b: st[b][1] for b in bands}
        O = {b: st[b][0] - st[b][2] for b in bands}
        sn_pred = float(np.sqrt(sum((P[b] / sig[b]) ** 2 for b in bands)))
        sn_obs = float(sum(O[b] * P[b] / sig[b] ** 2 for b in bands) / max(sn_pred, 1e-30))
        ratio = sn_obs / sn_pred if sn_pred > 0 else float("nan")
        # D7: uncertainty of the predicted counter-image S/N from the masked refit's covariance (lens block, amplitudes
        # held at their fitted values), by finite differences
        prim_d = ndimage.binary_dilation(prim2, iterations=1)

        def _snp(lp):
            uu = mm.lensed(lp[:10], lp[10], lp[11])
            uc = np.where(prim_d, 0.0, uu)
            return float(np.sqrt(sum((a2[b][2] * hd.conv(uc, b)[cap].sum() / sig[b]) ** 2 for b in bands)))
        sig_cov = float("nan")
        try:
            lp0 = np.array(r2.x[:12], float)
            base = _snp(lp0)
            g = np.zeros(12)
            for k in range(12):
                h = 1e-3 * max(1.0, abs(lp0[k]))
                q = lp0.copy()
                q[k] += h
                g[k] = (_snp(q) - base) / h
            J = r2.jac
            dof = max(sum(len(v) for v in mm.W.values()) - J.shape[1], 1)
            s2c = max(1.0, chi2(r2.fun) / dof)
            cov = np.linalg.pinv(J.T @ J)[:12, :12] * s2c
            sig_cov = float(np.sqrt(max(g @ cov @ g, 0.0)))
        except Exception:  # noqa: BLE001
            sig_cov = float("nan")
        llr, sigP = counter_llr(sn_pred, sn_obs, sig_cov if np.isfinite(sig_cov) else 0.0)
        # categorical result (v2.0 rule, kept for reference and for decide()); D7: with < 4 rotated nulls the noise
        # is 1.5 x statistical instead of NOT_TESTABLE
        if sn_pred < 5:
            result, why = "NOT_TESTABLE", "predicted counter-image < 5 sigma"
        elif sn_obs >= 3 and ratio >= 0.3:
            result, why = "PASS", "predicted >= 5 sigma and observed"
        else:
            result, why = "FAIL", "predicted >= 5 sigma, not observed at >= 3 sigma and >= 0.3x prediction"
        res["counter"] = {"result": result, "why": why, "sn_pred": sn_pred, "sn_obs": sn_obs, "ratio": ratio,
                          "n_null": int(nnull), "noise": "rotated nulls" if nnull >= 4 else "1.5 x statistical",
                          "masked_refit_theta_e": float(r2.x[0]), "n_images_masked_fit": len(comps2),
                          "llr": llr, "sig_pred": sigP, "sig_cov": sig_cov}
    elif ext_model >= 120.0:
        res["counter"] = {"result": "MERGED", "why": "single merged arc spanning >= 120 deg (images merged)", "llr": 0.0}
    else:
        res["counter"] = {"result": "NOT_TESTABLE", "why": "lens model images the source once", "llr": 0.0}
    # ---------------- colour consistency across images with observed S/N >= 5
    good = [i for i, ph in enumerate(phot) if ph is not None and ph["sn_obs_any"] >= 5]
    if len(good) >= 2:
        ts = []
        a = phot[good[0]]["stats"]
        for j in good[1:]:
            bb = phot[j]["stats"]
            for (b1, b2) in (("f062", "f146"), ("f106", "f213")):
                if b1 in a and b2 in a:
                    ts.append(colour_t(a[b1][0] - a[b1][2], a[b1][1], a[b2][0] - a[b2][2], a[b2][1],
                                       bb[b1][0] - bb[b1][2], bb[b1][1], bb[b2][0] - bb[b2][2], bb[b2][1]))
        res["colour"] = {"result": "FAIL" if max(abs(t) for t in ts) > 3 else "PASS", "t": ts, "n_images": len(good)}
    else:
        res["colour"] = {"result": "NOT_TESTABLE", "n_images": len(good)}
    # colour of the primary image relative to the host light in the same aperture (informational)
    if phot[0] is not None:
        a = phot[0]["stats"]
        hostap = {b: float(ims[b]["host"][apers[0]].sum()) for b in bands}
        ts = []
        for (b1, b2) in (("f062", "f146"), ("f106", "f213")):
            ts.append(colour_t(a[b1][0] - a[b1][2], a[b1][1], a[b2][0] - a[b2][2], a[b2][1],
                               hostap[b1], 0.02 * hostap[b1], hostap[b2], 0.02 * hostap[b2]))
        res["arc_vs_host_colour_t"] = ts
        res["arc_flux"] = {b: a[b][0] - a[b][2] for b in bands}
    # ---------------- tangential + curvature on the observed residual of the primary image
    res.update(curvature_check(hd, hostres, comp_conv[0], cx, cy, bands, wb, {b: ims[b]["host"] for b in bands}))
    obs_ext = res["curvature"].get("obs_extent_deg", 0.0)
    if res["counter"]["result"] == "MERGED" and obs_ext < 90.0:
        res["counter"] = {"result": "NOT_TESTABLE", "why": "model images merge but the observed arc spans %.0f deg < 90"
                          % obs_ext, "llr": 0.0}
    if len(comps) < 2 and obs_ext < 90.0:
        res["multiply_imaged"] = False
    return res


def curvature_check(hd, hostres, prim_conv, cx, cy, bands, wb, hostims):
    d = sum(hostres[b] * wb[b] for b in bands)
    pm = sum(prim_conv[b] * wb[b] for b in bands)
    sm = ndimage.gaussian_filter(np.where(hd.allvalid, d, 0.0), 1.0)
    var = sum(wb[b] ** 2 * hd.ctx.noise[b].get("sm_ratio", 0.5) ** 2
              * (np.where(np.isfinite(hd.E[b]), hd.E[b], 1e30) ** 2 + (EPS * hostims[b]) ** 2) for b in bands)
    snr = sm / np.sqrt(var)
    ap = (pm > 0.1 * pm.max()) & (snr > 2) if pm.max() > 0 else np.zeros(hd.shape, bool)
    lab, n = ndimage.label(ap)
    if n > 1:                                      # keep the piece holding most of the model image
        k = np.argmax(ndimage.sum(pm, lab, range(1, n + 1))) + 1
        ap = lab == k
    out = {"tangential": {"result": "UNINFORMATIVE"}, "curvature": {"result": "UNINFORMATIVE"}}
    if ap.sum() < 10:
        out["curvature"]["why"] = "fewer than 10 pixels above S/N 2 in the image aperture"
        return out
    w = np.clip(snr[ap], 0, None)
    xs, ys = hd.X[ap] - cx, hd.Y[ap] - cy
    mx, my = (w * xs).sum() / w.sum(), (w * ys).sum() / w.sum()
    Ra = float(np.hypot(mx, my))
    Rmean = float((w * np.hypot(xs, ys)).sum() / w.sum())
    cxx = (w * (xs - mx) ** 2).sum() / w.sum()
    cyy = (w * (ys - my) ** 2).sum() / w.sum()
    cxy = (w * (xs - mx) * (ys - my)).sum() / w.sum()
    ev = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
    lw = float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))
    ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    tang = np.arctan2(my, mx) + np.pi / 2
    mis = float(np.degrees(abs(np.angle(np.exp(2j * (ang - tang)))) / 2))
    th = np.arctan2(ys, xs)
    th0 = np.arctan2(my, mx)
    dth = np.angle(np.exp(1j * (th - th0)))
    lo, hi = np.percentile(dth, [5, 95])
    obs_ext = float(np.degrees(hi - lo))
    if obs_ext >= 180.0:
        Ra = Rmean
    tlen = float((hi - lo) * Ra)
    if mis <= 30:
        out["tangential"] = {"result": "PASS", "misalign_deg": mis, "lw": lw}
    elif lw >= 1.5:
        out["tangential"] = {"result": "FAIL", "misalign_deg": mis, "lw": lw}
    else:
        out["tangential"] = {"result": "UNINFORMATIVE", "misalign_deg": mis, "lw": lw}
    fwhm = hd.ctx.psf_info["stack"]["fwhm_as"]
    info = {"arc_R": Ra, "tang_len": tlen, "lw": lw, "npix": int(ap.sum()), "obs_extent_deg": obs_ext}
    ring = obs_ext >= 180.0
    if not ring and (tlen < 3 * fwhm or lw < 2.0):
        info.update(result="UNINFORMATIVE", why="arc shorter than 3 PSF FWHM or length/width < 2")
        out["curvature"] = info
        return out
    # Lens-centred curvature test. Circle centres are scanned along the line through the lens and the arc centroid
    # (t = 0 is the lens; negative t lies beyond the lens, i.e. a flatter arc). cost(t) = sum w (|p - c_t| - r_t)^2
    # with r_t the weighted mean distance. Allowed region: cost <= cost_min + 4 cost_min / N_beams (Delta chi^2 = 4
    # with the scatter estimated from the best fit; N_beams = pixels / PSF beam area). A straight line is the
    # t -> -infinity limit, costed by the minor-axis variance of the points. PASS needs an allowed centre within
    # max(0.3", 0.35 R_arc) of the lens and the straight line excluded.
    u = np.array([mx, my]) / max(np.hypot(mx, my), 1e-6)
    if ring:
        u = np.array([1.0, 0.0])
    R0 = max(Ra, 0.1)
    ts = np.linspace(-4 * R0, 0.8 * R0, 97)
    ts = np.unique(np.r_[ts, 0.0])
    W = w.sum()
    costs = []
    for t in ts:
        d = np.hypot(xs - t * u[0], ys - t * u[1])
        r = (w * d).sum() / W
        costs.append((w * (d - r) ** 2).sum())
    costs = np.array(costs)
    cost_line = float(ev[0] * W)                   # minor-axis variance x total weight
    if ring:
        cost_line = np.inf
    cmin = float(min(costs.min(), cost_line))
    sig_psf = fwhm / 2.355 / PIX
    beam = 2 * np.pi * (sig_psf ** 2 + 1.0)        # px, PSF plus the 1-px smoothing
    nb = max(ap.sum() / beam, 1.0)
    delta = 4.0 * cmin / nb
    c0 = float(costs[ts == 0.0][0])
    allowed = ts[costs <= cmin + delta]
    tol = max(0.3, 0.35 * Ra)
    # centred: some allowed centre lies within the tolerance of the lens (SIE arcs are not exact circles)
    centred_ok = bool(allowed.size and (np.abs(allowed) <= tol).any())
    line_excluded = cost_line > cmin + delta
    if ring:
        out["tangential"] = {"result": "PASS" if centred_ok else "FAIL", "misalign_deg": mis, "lw": lw, "ring": True}
    if not centred_ok:
        res = "FAIL"
    elif not line_excluded:
        res = "UNINFORMATIVE"
    else:
        res = "PASS" if out["tangential"]["result"] == "PASS" else "FAIL"
    tb = float(ts[np.argmin(costs)])
    info.update(result=res, best_centre_t=tb, allowed_t=[float(allowed.min()), float(allowed.max())] if allowed.size else None,
                cost_ratio_lens=c0 / max(cmin, 1e-30), cost_ratio_line=cost_line / max(cmin, 1e-30), n_beams=nb, tol=tol,
                why={"FAIL": "lens-centred circle excluded (or not tangential)",
                     "UNINFORMATIVE": "a straight segment fits as well", "PASS": ""}[res])
    out["curvature"] = info
    return out


# ============================================================================ per-host driver
def theta_e_sigma(fit):
    J = fit["lens"]["jac"]
    try:
        cov = np.linalg.pinv(J.T @ J)
    except np.linalg.LinAlgError:
        return float("nan")
    m = fit["lens"]["model"]
    dof = max(sum(len(v) for v in m.W.values()) - J.shape[1], 1)
    s2 = max(1.0, fit["lens"]["chi2"] / dof)
    return float(np.sqrt(max(cov[0, 0], 0) * s2))


def process(ctx, x, y, inject=None, bands=None, do_checks=True, polish_nfev=12):
    """Full v2 scoring of one host at cell pixel (x, y). Returns a JSON-able dict."""
    t0 = time.time()
    bands = tuple(bands or ctx.bands)
    hd = HostData(ctx, x, y, inject)
    if not hd.ok:
        return {"status": hd.status, "seconds": time.time() - t0}
    hp, him, hres, snr = stage_host(hd)
    segs = segments(hd, hres, snr, him["host"])
    out = {"status": "ok", "version": VERSION, "host": dict(zip(HOST_NAMES, map(float, hp))),
           "n_segments": len(segs),
           "top_segment": {k: v for k, v in segs[0].items() if not k.startswith("_")} if segs else None, "screen_sn": SCREEN_SN}
    if not segs or segs[0]["sn"] < SCREEN_SN:
        out.update(screened=True, score=0.0, theta_e=None, seconds=time.time() - t0)
        return out
    fit, hmods = fit_pair(hd, hp, him, segs, bands, polish_nfev=polish_nfev)
    fit["hmods"] = hmods
    L, A = fit["lens"], fit["alt"]
    ne = L["n_eff"]
    dk = sum(NPAR[c] for c in COMPS["lens"]) - sum(NPAR[c] for c in COMPS["alt"])
    # model-error correction: Delta chi^2 is divided by the alt model's reduced chi^2 when that exceeds 1 (both
    # chi^2 already carry the correlated-noise factor f), so badly modelled bright structure cannot inflate the score
    nu_alt = max(1.0, A["chi2"] / max(ne - sum(NPAR[c] for c in COMPS["alt"]) - 2 - 4 * len(bands), 1.0))
    dbic = (A["chi2"] - L["chi2"]) / nu_alt - dk * np.log(ne)
    lp = dict(zip(HOST_NAMES + LENS_NAMES + ["nuis_" + k for k in BLOB_NAMES], map(float, L["xfull"])))
    out.update(screened=False, score=float(dbic), dchi2=float(A["chi2"] - L["chi2"]), n_eff=ne, chi2nu_alt=nu_alt,
               chi2_lens=L["chi2"], chi2_alt=A["chi2"], theta_e=lp["theta_e"], theta_e_sigma=theta_e_sigma(fit),
               lens_params=lp, alt_params=dict(zip(HOST_NAMES + ["a_" + k for k in BLOB_NAMES] + ["b_" + k for k in BLOB_NAMES],
                                   map(float, A["xfull"]))),
               nfev={"lens": L["nfev"], "alt": A["nfev"]},
               src_flux={b: float(L["amps"][b][2]) for b in bands})
    if do_checks:
        out["checks"] = checks(hd, fit, bands)
    out["seconds"] = time.time() - t0
    return out


CONFIRM_RULES = {
    # name: (allowed counter results, colour requirement, curvature requirement)
    "Ra": (("PASS", "MERGED"), "not_fail", "pass"),
    "Rb": (("PASS",), "not_fail", "pass"),
    "Rc": (("PASS",), "pass", "not_fail"),
    "Rd": (("PASS",), "pass", "pass"),
}
CONFIRM_RULE = "Rc"          # set from training by rule C1 (T_c = 500; use decide(rec, T, rule) with T_c) (PREDECLARATION_v2.md, amendment D2)


def decide(rec, T, rule=None):
    """v2 decision levels from a process() record, the detection threshold T (Delta BIC) and a confirmation rule."""
    if rec.get("status") != "ok" or rec.get("screened", True):
        return {"detected": False, "confirmed": False}
    ch = rec.get("checks", {})
    det = (rec["score"] >= T and ch.get("multiply_imaged", False)
           and ch.get("tangential", {}).get("result") != "FAIL")
    cnt, col, cur = CONFIRM_RULES[rule or CONFIRM_RULE]
    c = (ch.get("counter") or {}).get("result")
    o = (ch.get("colour") or {}).get("result")
    v = (ch.get("curvature") or {}).get("result")
    conf = (det and c in cnt
            and (o != "FAIL" if col == "not_fail" else o == "PASS")
            and (v == "PASS" if cur == "pass" else v != "FAIL"))
    return {"detected": bool(det), "confirmed": bool(conf)}


# ============================================================================ D7: cascade and ensemble (v2.2 API)
ENSEMBLE_JITTER = ((0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.0, 0.3), (0.0, -0.3))    # px
T_DET, T_CONF = 1000.0, 500.0         # Part B thresholds (rule T1 detection, rule C1 confirmation T_c)
_WORST = {"FAIL": 0, "NOT_TESTABLE": 1, "UNINFORMATIVE": 1, "MERGED": 1, None: 1, "PASS": 2}


def _check(rec, name):
    v = (rec.get("checks") or {}).get(name)
    return v.get("result") if isinstance(v, dict) else v


def _mode(vals):
    """Most common value; ties go to the more conservative (FAIL < untestable < PASS)."""
    from collections import Counter
    c = Counter(vals)
    top = max(c.values())
    return sorted([v for v, n in c.items() if n == top], key=lambda v: _WORST.get(v, 1))[0]


def stage1_detected(rec, T=0.0):
    """Cascade gate (D7, fix pass F1): a v2.1 single fit with score > T (default 0: any lens preference), multiply
    imaged and tangential not FAIL. Only gated hosts get the ensemble."""
    if rec.get("status") != "ok" or rec.get("screened", True):
        return False
    ch = rec.get("checks", {})
    return bool(rec["score"] > T and ch.get("multiply_imaged", False) and _check(rec, "tangential") != "FAIL")


def _shift_int(a, sx, sy):
    """Move array content by integer (sx, sy) pixels (x to the right, y down), zero-filled."""
    out = np.zeros_like(a)
    ny, nx = a.shape
    ys, yd = (slice(0, ny - sy), slice(sy, ny)) if sy >= 0 else (slice(-sy, ny), slice(0, ny + sy))
    xs, xd = (slice(0, nx - sx), slice(sx, nx)) if sx >= 0 else (slice(-sx, nx), slice(0, nx + sx))
    out[yd, xd] = a[ys, xs]
    return out


def realign_stamps(inject, x, y, x2, y2):
    """Injection stamps are cut on the integer grid of round(x), round(y) (cell.Cell.cutout). For a cutout at
    (x2, y2) the same sky flux sits (round(x) - round(x2), round(y) - round(y2)) pixels away (bug fix B1, D8 note)."""
    if inject is None:
        return None
    dx = int(round(float(x))) - int(round(float(x2)))
    dy = int(round(float(y))) - int(round(float(y2)))
    if dx == 0 and dy == 0:
        return inject
    return {b: _shift_int(np.asarray(a), dx, dy) for b, a in inject.items()}


def ensemble(ctx, x, y, base=None, jitters=ENSEMBLE_JITTER, **kw):
    """D7 stage 2: v2.1 process() at each centre jitter; median dBIC and theta_E, majority checks, median counter LLR.
    Injection stamps (kw['inject']) are re-aligned to each jittered cutout (bug fix B1)."""
    runs = []
    inj = kw.pop("inject", None)
    for jx, jy in jitters:
        if base is not None and jx == 0.0 and jy == 0.0:
            runs.append(base)
        else:
            runs.append(process(ctx, x + jx, y + jy, inject=realign_stamps(inj, x, y, x + jx, y + jy), **kw))
    ok = [r for r in runs if r.get("status") == "ok" and not r.get("screened", True)]
    out = {"n_runs": len(runs), "n_ok": len(ok), "jitters": [list(j) for j in jitters],
           "scores": [r.get("score") for r in runs], "theta_es": [r.get("theta_e") for r in runs]}
    if not ok:
        out.update(score=None, theta_e=None)
        return out
    mi = [bool((r.get("checks") or {}).get("multiply_imaged", False)) for r in ok]
    out.update(score=float(np.median([r["score"] for r in ok])), theta_e=float(np.median([r["theta_e"] for r in ok])),
               theta_e_spread=float(np.ptp([r["theta_e"] for r in ok])),
               multiply_imaged=bool(sum(mi) * 2 > len(mi)),
               counter_llr=float(np.median([((r.get("checks") or {}).get("counter") or {}).get("llr", 0.0) or 0.0 for r in ok])),
               counter=_mode([_check(r, "counter") for r in ok]), colour=_mode([_check(r, "colour") for r in ok]),
               tangential=_mode([_check(r, "tangential") for r in ok]), curvature=_mode([_check(r, "curvature") for r in ok]))
    return out


T_GATE = 0.0                # D7 fix pass: gate on any positive lens preference (was T_c); see PREDECLARATION D7-F1


def cascade(ctx, x, y, T_gate=T_GATE, **kw):
    """D7 API: stage 1 = one v2.1 fit; stage 2 = the 5-jitter ensemble, only if stage 1 is a detection at T_gate."""
    base = process(ctx, x, y, **kw)
    gated = stage1_detected(base, T_gate)
    return {"version": VERSION, "stage1": base, "gated": gated,
            "ensemble": ensemble(ctx, x, y, base=base, **kw) if gated else None}


def decide_cascade(c, T=T_DET, Tc=T_CONF, llr_c=LLR_C):
    """D7 decision (rule Rg). Not gated: not detected, not confirmed. Gated, from the ensemble:
    detected  = median dBIC >= T  and majority multiply imaged and tangential (mode) not FAIL;
    confirmed = median dBIC >= Tc and majority multiply imaged and tangential not FAIL
                and median counter LLR >= llr_c and colour (mode) PASS and curvature (mode) not FAIL."""
    e = c.get("ensemble")
    if not c.get("gated") or not e or e.get("score") is None:
        return {"detected": False, "confirmed": False}
    geo = e["multiply_imaged"] and e["tangential"] != "FAIL"
    det = bool(e["score"] >= T and geo)
    conf = bool(e["score"] >= Tc and geo and e["counter_llr"] >= llr_c and e["colour"] == "PASS"
                and e["curvature"] != "FAIL")
    return {"detected": det, "confirmed": conf}
