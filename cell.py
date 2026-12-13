"""Load one Roman L3 skycell in all available bands and process host galaxies through the arc finder.

Requires the approved scratch venv (asdf, roman_datamodels, gwcs, numpy, scipy, pyarrow).
"""
import json
from pathlib import Path

import asdf
import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage

import criteria
import lenscore as lc

BANDS = ("f062", "f106", "f146", "f158", "f213")
DETECT = ("f106", "f146", "f158")            # inverse-variance stack used for detection
PIX = 0.0549835                               # arcsec; checked against meta.wcsinfo.pixel_scale at load
HALF_AS = 4.0                                 # cutout half-size, arcsec
RMAX_MODEL_AS = 4.0


def find_files(data_dir, cell):
    out = {}
    for b in BANDS:
        hits = sorted(Path(data_dir).glob("r01061_p_v*_%s_%s_coadd.asdf" % (cell, b)))
        if hits:
            out[b] = hits[0]
    cat = sorted(Path(data_dir).glob("r01061_p_v*_%s_f146_cat.parquet" % cell))
    return out, (cat[0] if cat else None)


def provenance(meta, path):
    """Calibration provenance of one L3 product: software version, CRDS contexts of its input exposures,
    and the reading-library versions. The WCS is always the product's own gwcs object (never approximated)."""
    import gwcs
    import roman_datamodels
    ctx = set()
    try:
        for row in meta["individual_image_meta"]["ref_file"]["crds"]:
            v = dict(row) if not isinstance(row, str) else {"context": row}
            ctx.add(str(v.get("context")))
    except Exception as e:  # recorded, not fatal
        ctx.add("unreadable: " + type(e).__name__)
    return {"file": Path(path).name, "calibration_software_version": str(meta.get("calibration_software_version")),
            "crds_contexts": sorted(ctx), "asdf": asdf.__version__, "roman_datamodels": roman_datamodels.__version__,
            "gwcs": gwcs.__version__, "wcs": "product gwcs (meta.wcs)"}


def same_grid(a, b):
    """v1.1 deviation (11 Dec): exact shape; floats equal to 1e-9 relative. 63y61 F106 differed from the other bands
    only in pixel_scale at 3e-12 relative (float round-off; <1e-7 px across 5000 px), which v1's exact == refused."""
    if list(a["image_shape"]) != list(b["image_shape"]):
        return False
    for k in ("ra_ref", "dec_ref", "x_ref", "y_ref", "pixel_scale", "orientation_ref"):
        x, y = float(a[k]), float(b[k])
        if abs(x - y) > 1e-9 * max(abs(x), abs(y), 1.0):
            return False
    return True


class Cell:
    def __init__(self, data_dir, cell):
        self.cell = cell
        files, self.catfile = find_files(data_dir, cell)
        self.files = files
        self.img, self.err, self.wcsinfo, self.prov = {}, {}, {}, {}
        self.wcs = None
        for b, p in files.items():
            with asdf.open(p, lazy_load=False, memmap=False) as af:
                t = af.tree["roman"]
                self.img[b] = np.array(t["data"], dtype=np.float32)
                self.err[b] = np.array(t["err"], dtype=np.float32)
                wi = dict(t["meta"]["wcsinfo"])
                self.wcsinfo[b] = {k: wi[k] for k in ("ra_ref", "dec_ref", "x_ref", "y_ref", "pixel_scale",
                                                        "orientation_ref", "image_shape")}
                if self.wcs is None or b == "f146":
                    self.wcs = t["meta"]["wcs"]
                self.prov[b] = provenance(t["meta"], p)
        ref = self.wcsinfo.get("f146") or next(iter(self.wcsinfo.values()))
        for b, w in self.wcsinfo.items():
            if not same_grid(w, ref):
                raise ValueError("skycell grids differ between bands in %s: %s" % (cell, b))
        self.pix = ref["pixel_scale"] * 3600.0
        if abs(self.pix - PIX) > 1e-4:
            raise ValueError("unexpected pixel scale %.6f" % self.pix)
        self.shape = tuple(ref["image_shape"])
        # inverse-variance detection stack
        num = np.zeros(self.shape, np.float64)
        den = np.zeros(self.shape, np.float64)
        for b in DETECT:
            if b in self.img:
                e = self.err[b].astype(np.float64)
                w = np.where(np.isfinite(e) & (e > 0) & np.isfinite(self.img[b]), 1.0 / np.maximum(e, 1e-12) ** 2, 0)
                num += w * np.nan_to_num(self.img[b])
                den += w
        self.stack = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan).astype(np.float32)
        self.stack_err = np.where(den > 0, 1 / np.sqrt(np.maximum(den, 1e-30)), np.nan).astype(np.float32)

    def sky_to_pix(self, ra, dec):
        x, y = self.wcs.invert(ra, dec)
        return np.asarray(x), np.asarray(y)

    def pix_to_sky(self, x, y):
        ra, dec = self.wcs(x, y)
        return np.asarray(ra), np.asarray(dec)

    def cutout(self, arr, x, y, half_px):
        xi, yi = int(round(float(x))), int(round(float(y)))
        ny, nx = arr.shape
        x0, x1, y0, y1 = xi - half_px, xi + half_px + 1, yi - half_px, yi + half_px + 1
        if x0 < 0 or y0 < 0 or x1 > nx or y1 > ny:
            return None, None
        return arr[y0:y1, x0:x1].copy(), (float(x) - x0, float(y) - y0)


def load_catalogue(path):
    t = pq.read_table(path)
    return {c: np.asarray(t.column(c)) for c in t.column_names}


HOST_MAG = (15.0, 22.0)      # F146 kron AB magnitude range for host galaxies (predeclared)


def select_hosts(cat):
    m = cat["kron_abmag"]
    ext = cat["is_extended"].astype(bool)
    return np.where(ext & np.isfinite(m) & (m >= HOST_MAG[0]) & (m <= HOST_MAG[1]))[0]


def select_stars(cat):
    m = cat["kron_abmag"]
    ext = cat["is_extended"].astype(bool)
    nn = cat["nn_distance"]
    return np.where(~ext & np.isfinite(m) & (m > 18.0) & (m < 22.0) & (nn > 2.0))[0]   # nn_distance is in arcsec


def measure_psf(cell, cat, arrays):
    """Gaussian-equivalent FWHM (arcsec) per array from isolated unsaturated stars: median of moment FWHMs."""
    idx = select_stars(cat)
    out = {}
    for name, arr in arrays.items():
        fw = []
        for i in idx:
            c, cen = cell.cutout(arr, cat["x_centroid"][i], cat["y_centroid"][i], 12)
            if c is None or not np.isfinite(c).all():
                continue
            c = c - np.median(np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]]))
            yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]]
            w = np.clip(c, 0, None) * (np.hypot(xx - 12, yy - 12) <= 7)
            s = w.sum()
            if s <= 0:
                continue
            mx, my = (w * xx).sum() / s, (w * yy).sum() / s
            var = (w * ((xx - mx) ** 2 + (yy - my) ** 2)).sum() / s / 2
            fw.append(2.355 * np.sqrt(var) * cell.pix)
        out[name] = {"fwhm_as": float(np.median(fw)) if fw else None, "n": len(fw)}
    return out


def smoothed_snr(res, valid, psf_sigma_px, centre, inner_px):
    """Smooth with a PSF-sized Gaussian, normalise by the empirical robust scatter (handles correlated noise)."""
    r = np.where(valid, res, 0.0)
    wts = ndimage.gaussian_filter(valid.astype(float), psf_sigma_px)
    sm = ndimage.gaussian_filter(r, psf_sigma_px) / np.maximum(wts, 1e-3)
    ny, nx = res.shape
    y, x = np.mgrid[0:ny, 0:nx]
    far = valid & (np.hypot(x - centre[0], y - centre[1]) > inner_px) & (wts > 0.9)
    v = sm[far]
    if v.size < 50:
        return None, None
    mad = 1.4826 * np.median(np.abs(v - np.median(v)))
    return (sm - np.median(v)) / max(mad, 1e-12), mad


def process_host(cell, x, y, psf_sigma_px, inject=None, bands_for_colour=BANDS, geom_only=True):
    """Run host subtraction and the arc finder on the detection stack; measure each arc in every band.

    inject: optional dict band -> image (cutout-sized) added before modelling (injection-recovery).
    Returns dict with arcs (list), host shape and per-band arc S/N.
    """
    half = int(round(HALF_AS / cell.pix))
    cut, cen = cell.cutout(cell.stack, x, y, half)
    if cut is None:
        return {"status": "edge_or_gap"}
    cx, cy = cen
    valid = np.isfinite(cut)
    if valid.mean() < 0.9:
        return {"status": "edge_or_gap"}
    if inject is not None:
        cut = cut + inject["stack"]
    cut = np.where(valid, cut, 0.0)
    model, res, (q, pa) = lc.host_model(cut, valid, cx, cy, RMAX_MODEL_AS / cell.pix)
    snr, mad = smoothed_snr(res, valid, psf_sigma_px["stack"], (cx, cy), 0.3 / cell.pix)
    if snr is None:
        return {"status": "no_noise_region"}
    arcs_all = lc.find_arcs(snr, valid, cx, cy, cell.pix)
    arcs = [a for a in arcs_all if criteria.passes_geom(a)] if geom_only else arcs_all
    # per-band forced measurement of each arc's segment
    if arcs:
        lab, _ = ndimage.label(np.where(valid, snr, 0) > 2.0)
        for b in bands_for_colour:
            if b not in cell.img:
                continue
            cb, _ = cell.cutout(cell.img[b], x, y, half)
            vb = np.isfinite(cb)
            if inject is not None and b in inject:
                cb = cb + inject[b]
            cb = np.where(vb, cb, 0.0)
            _, rb, _ = lc.host_model(cb, vb, cx, cy, RMAX_MODEL_AS / cell.pix)
            snb, madb = smoothed_snr(rb, vb, psf_sigma_px.get(b, psf_sigma_px["stack"]), (cx, cy), 0.3 / cell.pix)
            for a in arcs:
                m = (lab == a["label"]) & vb
                if snb is None or m.sum() == 0:
                    a["sn_" + b] = None
                    a["flux_" + b] = None
                    continue
                a["sn_" + b] = float(snb[m].mean() * np.sqrt(m.sum() / max(1.0, 2 * np.pi * psf_sigma_px["stack"] ** 2)))
                a["flux_" + b] = float(rb[m].sum())
        for a in arcs:
            a["counter_sn"] = lc.counter_image(snr, valid, cx, cy, cell.pix, a)
    return {"status": "ok", "q": q, "pa": pa, "noise_mad": mad, "arcs": arcs, "centre": (cx, cy),
            "n_segments": len(arcs_all), "all_mid": [(a["mid_dx"], a["mid_dy"], a["sn_int"]) for a in arcs_all]}
