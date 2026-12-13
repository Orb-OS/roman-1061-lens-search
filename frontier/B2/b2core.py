"""Frontier B2 core: detection-free population inference (PROTOTYPE; nothing here is a discovery claim).

Reuses, never edits: cell.py (Cell grid checks, stack recipe, select_hosts, smoothed_snr), lenscore.py (host_model,
find_arcs), criteria.py (passes_geom), field_controls.py (known-lens list), v2/inject_v2.py + v3/inject_v3.py
(SIE + shear renderer and the v3 arc SED), the v2 per-cell PSF caches (v2work/ctx_<cell>.npz/.json, read only).

Per host: host-subtracted, PSF-smoothed residual S/N map on the F106/F146/F158 inverse-variance stack (exactly the
cell.Cell recipe), then the v1 arc finder; the host's statistic is (A, R) = (integrated S/N, radius) of its strongest
geometry-passing (tangential, arc-like) residual segment, or A = 0 if none. The field summary is the histogram of
(A, R, host-brightness) over ALL hosts (no per-host threshold or candidate list). See DESIGN.md.
"""
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
for p in (EXP / "v3", EXP / "v2", EXP, EXP / "review_records" / "phys"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import asdf                      # noqa: E402
import numpy as np               # noqa: E402

import cell as C                 # noqa: E402
import criteria                  # noqa: E402
import field_controls as FC      # noqa: E402
import lenscore as lc            # noqa: E402
import inject_v2 as I2           # noqa: E402
import inject_v3 as I3           # noqa: E402

DATA = Path(r"<HOME>\AppData\Local\Temp\claude\s\034032520600\scratchpad\data")
PSF_CACHE = Path(r"<HOME>\AppData\Local\Temp\claude\s\034032520600\scratchpad\v2work")
WORK = Path(r"<WORKDIR>\frontier\B2")

TRAIN_CELLS = ("054m53x60y62", "054m53x61y61", "054m53x62y57")
EVAL_CELLS = ("054m53x61y65", "054m53x62y63", "054m53x63y57", "054m53x63y64")
ALL_CELLS = TRAIN_CELLS + EVAL_CELLS
# injection PSF = the empirical PSF of a DIFFERENT cell of the same split (a realistic PSF mismatch, as v2/v3)
PSF_PARTNER = {"054m53x60y62": "054m53x61y61", "054m53x61y61": "054m53x62y57", "054m53x62y57": "054m53x60y62",
               "054m53x61y65": "054m53x62y63", "054m53x62y63": "054m53x63y57", "054m53x63y57": "054m53x63y64",
               "054m53x63y64": "054m53x61y65"}
INJ_BANDS = C.DETECT                       # f106, f146, f158: the stack bands (the statistic uses the stack only)
HALF_AS = C.HALF_AS                        # 4.0" cutout half-size, as v1 process_host
RMAX_MODEL_AS = C.RMAX_MODEL_AS
KNOWN_EXCL_AS = 8.0                        # mock pools exclude hosts within 8" of any catalogued lens (as v2)
TE_RANGE = (0.5, 2.5)                      # shared rule: theta_E 0.5-2.5"
TE_SIGLN = 0.4                             # fixed lognormal width (v3 real-like width)


class LightCell:
    """Stack bands only (f106/f146/f158 data + err) and the F146 catalogue and WCS. Same grid checks and the same
    inverse-variance stack as cell.Cell; skips F062/F213 to stay inside the 4 GB budget."""

    def __init__(self, cell, data_dir=DATA):
        self.cell = cell
        files, self.catfile = C.find_files(data_dir, cell)
        self.wcsinfo, self.w = {}, {}
        self.wcs = None
        num = den = None
        for b in INJ_BANDS:
            with asdf.open(files[b], lazy_load=True, memmap=False) as af:
                t = af.tree["roman"]
                d = np.array(t["data"], dtype=np.float32)
                e = np.array(t["err"], dtype=np.float32)
                wi = dict(t["meta"]["wcsinfo"])
                self.wcsinfo[b] = {k: wi[k] for k in ("ra_ref", "dec_ref", "x_ref", "y_ref", "pixel_scale",
                                                        "orientation_ref", "image_shape")}
                if b == "f146":
                    self.wcs = t["meta"]["wcs"]
            # cell.Cell recipe: w = 1/err^2 where err and data are finite and err > 0
            w = np.where(np.isfinite(e) & (e > 0) & np.isfinite(d), 1.0 / np.maximum(e, 1e-12) ** 2, 0).astype(np.float32)
            del e
            if num is None:
                num = np.zeros(d.shape, np.float64)
                den = np.zeros(d.shape, np.float64)
            num += w * np.nan_to_num(d)
            den += w
            self.w[b] = w
            del d
        ref = self.wcsinfo["f146"]
        for b, wi in self.wcsinfo.items():
            if not C.same_grid(wi, ref):
                raise ValueError("grids differ in %s: %s" % (cell, b))
        self.pix = ref["pixel_scale"] * 3600.0
        if abs(self.pix - C.PIX) > 1e-4:
            raise ValueError("unexpected pixel scale")
        self.shape = tuple(ref["image_shape"])
        self.stack = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan).astype(np.float32)
        del num
        self.den = den.astype(np.float32)
        del den

    def sky_to_pix(self, ra, dec):
        x, y = self.wcs.invert(ra, dec)
        return np.asarray(x), np.asarray(y)

    def pix_to_sky(self, x, y):
        ra, dec = self.wcs(x, y)
        return np.asarray(ra), np.asarray(dec)

    def cutout(self, arr, x, y, half_px):
        return C.Cell.cutout(self, arr, x, y, half_px)


def load_psf(cell):
    z = np.load(PSF_CACHE / ("ctx_%s.npz" % cell))
    meta = json.loads((PSF_CACHE / ("ctx_%s.json" % cell)).read_text())
    return {k: z[k] for k in z.files}, meta["psf_info"]


def host_table(lcell, cat):
    """v1 host list (cell.select_hosts: F146 kron 15-22, is_extended) with the 4" cutout inside the cell, plus
    distance to the nearest catalogued lens. Returns dict of arrays."""
    half = int(round(HALF_AS / C.PIX))
    idx = C.select_hosts(cat)
    x, y = cat["x_centroid"][idx], cat["y_centroid"][idx]
    ny, nx = lcell.shape
    pad = half + 2
    ok = (x > pad) & (x < nx - pad) & (y > pad) & (y < ny - pad)
    idx, x, y = idx[ok], x[ok], y[ok]
    known, _ = FC.load_known()
    dmin = np.full(len(idx), np.inf)
    for k in known:
        kx, ky = lcell.sky_to_pix(k["ra"], k["dec"])
        kx, ky = float(kx), float(ky)
        if np.isfinite(kx) and np.isfinite(ky):
            dmin = np.minimum(dmin, np.hypot(x - kx, y - ky) * C.PIX)
    q = 1.0 - np.where(np.isfinite(cat["ellipticity"][idx]), cat["ellipticity"][idx], 0.2)
    phi = np.radians(np.where(np.isfinite(cat["orientation_pix"][idx]), cat["orientation_pix"][idx], 0.0))
    return {"row": idx.astype(np.int64), "x": x.astype(np.float64), "y": y.astype(np.float64),
            "mag": cat["kron_abmag"][idx].astype(np.float64), "known_d_as": dmin, "q": q, "phi": phi}


SEG_KEYS = ("sn_int", "radius", "az_extent_deg", "polar_elong", "misalign_deg", "curv_gain", "curv_centre_off",
            "curv_radius", "npix", "counter_sn")


def host_stat(lcell, x, y, sig_px, inj=None):
    """(segments, status) for one host: every geometry-passing (tangential arc-like) residual segment as a list of
    SEG_KEYS values. inj: dict band -> stamp (cutout-sized) or None. status 1 = edge/gap, 2 = no noise region."""
    half = int(round(HALF_AS / C.PIX))
    cut, cen = lcell.cutout(lcell.stack, x, y, half)
    if cut is None:
        return [], 1
    valid = np.isfinite(cut)
    if valid.mean() < 0.9:
        return [], 1
    if inj is not None:
        num = np.zeros(cut.shape, np.float64)
        for b in INJ_BANDS:
            wb, _ = lcell.cutout(lcell.w[b], x, y, half)
            num += wb * inj[b]
        den, _ = lcell.cutout(lcell.den, x, y, half)
        cut = cut + np.where(den > 0, num / np.maximum(den, 1e-30), 0.0)
    cx, cy = cen
    cut = np.where(valid, cut, 0.0)
    _, res, _ = lc.host_model(cut, valid, cx, cy, RMAX_MODEL_AS / C.PIX)
    snr, _ = C.smoothed_snr(res, valid, sig_px, (cx, cy), 0.3 / C.PIX)
    if snr is None:
        return [], 2
    arcs = [a for a in lc.find_arcs(snr, valid, cx, cy, C.PIX) if criteria.passes_geom(a)]
    segs = []
    for a in arcs:
        cs = lc.counter_image(snr, valid, cx, cy, C.PIX, a)
        segs.append([round(float(a[k]), 4) for k in SEG_KEYS[:-1]] + [round(float(cs), 3) if np.isfinite(cs) else None])
    return segs, 0


def render_injection(lcell, x, y, theta_e, host_q, host_phi, rng, psfs):
    """v3 injection (inject_v3.draw: SIE + shear, exponential source + clumps, F146 AB 21.5-25, L003345 SED with
    tilt) rendered by inject_v2.render on the 4" cutout grid with the partner cell's empirical PSFs."""
    half = int(round(HALF_AS / C.PIX))
    p = I3.draw(rng, theta_e, host_q, host_phi)
    c, cen = lcell.cutout(lcell.stack, x, y, half)
    flat = I2.render(c.shape, cen[0], cen[1], p, psfs, INJ_BANDS)
    return {b: flat[b] * p["sed"][b] for b in INJ_BANDS}, p


def sig_px_for(cell):
    _, info = load_psf(cell)
    return info["stack"]["fwhm_as"] / 2.355 / C.PIX


# ----------------------------------------------------------------------------- theta_E distributions
def te_lognormal_pdf(t, med, sig=TE_SIGLN, rng_=TE_RANGE):
    """Truncated lognormal density on [0.5, 2.5]."""
    from scipy.stats import norm
    a, b = (np.log(rng_[0] / med)) / sig, (np.log(rng_[1] / med)) / sig
    z = (np.log(t) - np.log(med)) / sig
    pdf = norm.pdf(z) / (sig * t) / max(norm.cdf(b) - norm.cdf(a), 1e-300)
    return np.where((t >= rng_[0]) & (t <= rng_[1]), pdf, 0.0)


def te_mean(med, sig=TE_SIGLN, rng_=TE_RANGE):
    """Mean of the truncated lognormal (monotone in med): the reported 'mean theta_E'."""
    t = np.linspace(rng_[0], rng_[1], 4001)
    p = te_lognormal_pdf(t, med, sig, rng_)
    return float((p * t).sum() / p.sum())          # uniform grid: ratio of Riemann sums


def peak_rss_mb():
    """Peak working set of this process (Windows), MB."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        f = k32.K32GetProcessMemoryInfo
        f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        f.restype = wintypes.BOOL
        if not f(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return float("nan")
        return c.PeakWorkingSetSize / 2 ** 20
    except Exception:
        return float("nan")


def set_low_priority():
    try:
        import ctypes
        BELOW_NORMAL = 0x00004000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL)
    except Exception:
        pass


def disk_free_gb(path="<DRIVE>\\"):
    import shutil
    return shutil.disk_usage(path).free / 2 ** 30


def check_disk(floor_gb=22.0):
    f = disk_free_gb()
    if f < floor_gb:
        raise SystemExit("STOP: C: free %.2f GB below the %.0f GB floor" % (f, floor_gb))
    return f


def draw_te(rng, med, sig=TE_SIGLN, rng_=TE_RANGE):
    while True:
        t = float(med * np.exp(sig * rng.normal()))
        if rng_[0] <= t <= rng_[1]:
            return t
