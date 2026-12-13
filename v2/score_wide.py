"""Score one wide review cutout (e.g. 24" = 439 px) with v1 and v2, with PSF and noise measured in the cutout itself.

The wide NPZ (keys f062..f213, stack; optional err_<band> / err_stack) is centred on round(x), round(y) of the host's
catalogue centroid (cell.Cell.cutout convention). This builds a small context that behaves like v2core.CellContext:
  * pixels: the cutout itself (no padding needed; v2 needs a 12" box);
  * centre: the catalogue sub-pixel centroid (v2 is sensitive to it; PREDECLARATION_v2.md D5);
  * err: the NPZ err arrays if present, else a constant per band from the cutout's own robust sky scatter
    (marked "empirical constant err");
  * PSF: an empirical PSF from catalogue stars (cell.select_stars) that fall inside the cutout, using v2core's
    stacking with a lower minimum of MIN_STARS; else the median of the cached empirical PSFs of other cells
    (marked "borrowed"); else a Gaussian;
  * noise calibration (s, f, sm_ratio): with NPZ err, v2core.noise_calib on the cutout (fewer patches); without err,
    the medians over the cached cells (a 24" cutout is too small to measure the correlated-noise factor f).

  python score_wide.py --npz WIDE.npz --catalogue CAT.parquet --label N --cache DIR --out FILE.jsonl
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

import v2core as V

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cell as C            # noqa: E402
import select_cuts          # noqa: E402

MIN_STARS = 2


class WideCell:
    cutout = C.Cell.cutout

    def __init__(self, z, x0, y0):
        self.pix = V.PIX
        self.img, self.err, self.err_kind = {}, {}, {}
        for b in V.BANDS:
            if b in z.files:
                self.img[b] = z[b].astype(np.float32)
        self.stack = z["stack"].astype(np.float32)
        self.shape = self.stack.shape
        for b in list(self.img) + ["stack"]:
            a = self.stack if b == "stack" else self.img[b]
            k = "err_" + b
            det = [d for d in C.DETECT if "err_" + d in z.files]
            if k in z.files:
                e, kind = z[k].astype(np.float32), "npz err"
            elif b == "stack" and det:
                # the stack is cell.Cell's inverse-variance F106+F146+F158 combination: same err combination
                den = sum(np.where(z["err_" + d] > 0, 1.0 / np.maximum(z["err_" + d], 1e-12) ** 2, 0.0) for d in det)
                e, kind = np.where(den > 0, 1.0 / np.sqrt(np.maximum(den, 1e-30)), np.nan).astype(np.float32), \
                    "npz err (inverse-variance stack of %s)" % "+".join(det)
            else:
                v = a[np.isfinite(a)]
                v = v - np.median(v)
                sig = 1.4826 * np.median(np.abs(v))
                # clip sources and re-estimate
                v = v[np.abs(v) < 3 * sig]
                sig = 1.4826 * np.median(np.abs(v - np.median(v)))
                e, kind = np.full(self.shape, sig, np.float32), "empirical constant err"
            if b == "stack":
                self.stack_err = e
            else:
                self.err[b] = e
            self.err_kind[b] = kind
        self.x0, self.y0 = x0, y0


class WideContext:
    def __init__(self, npz, cat, label, cache_dir):
        z = np.load(npz)
        n = z["stack"].shape[0]
        half = n // 2
        j = np.where(cat["label"] == label)[0][0]
        xh, yh = float(cat["x_centroid"][j]), float(cat["y_centroid"][j])
        x0, y0 = int(round(xh)) - half, int(round(yh)) - half
        self.cell = WideCell(z, x0, y0)
        self.x, self.y = xh - x0, yh - y0
        self.name = Path(npz).stem.split("_")[0]
        self.bands = [b for b in V.BANDS if b in self.cell.img]
        # catalogue shifted into cutout coordinates, restricted to rows inside it
        inside = ((cat["x_centroid"] - x0 > 0) & (cat["x_centroid"] - x0 < n - 1) &
                  (cat["y_centroid"] - y0 > 0) & (cat["y_centroid"] - y0 < n - 1))
        sub = {k: v[inside] for k, v in cat.items()}
        sub["x_centroid"] = sub["x_centroid"] - x0
        sub["y_centroid"] = sub["y_centroid"] - y0
        self.cat = sub
        self.n_stars_in_cutout = len(C.select_stars(sub))
        borrowed = self._borrowed(cache_dir)
        self.psf, self.psf_info, self.noise = {}, {}, {}
        rng = np.random.default_rng(20261211)
        for b in self.bands + ["stack"]:
            a = self.cell.stack if b == "stack" else self.cell.img[b]
            e = self.cell.stack_err if b == "stack" else self.cell.err[b]
            p, nst = self._psf(a)
            if p is not None:
                kind = "empirical (cutout stars)"
            elif b in borrowed:
                p, kind = borrowed[b], "borrowed (median of cached cell PSFs)"
            else:
                p, kind = V.gauss_psf(0.25), "gaussian"
            self.psf[b] = p
            self.psf_info[b] = {"kind": kind, "n_stars": nst, "fwhm_as": V.psf_fwhm(p)}
            bn = self._borrowed_noise(cache_dir, b)
            if self.cell.err_kind[b] == "empirical constant err" and bn is not None:
                # no err map: the cutout's robust sky scatter is the pixel sigma; the err-map scale s, correlated-noise
                # factor f and sm_ratio are the medians over the cached cells (a 24" cutout is too small to measure f)
                sig = float(np.nanmedian(e))
                e = np.full(self.cell.shape, sig / bn["s"], np.float32)
                if b == "stack":
                    self.cell.stack_err = e
                else:
                    self.cell.err[b] = e
                self.noise[b] = dict(bn, sigma_pix=sig, source="borrowed s/f/sm_ratio (median of cached cells)")
                continue
            try:
                self.noise[b] = V.noise_calib(np.where(np.isfinite(a), a, np.nan), e, rng, n=200)
            except Exception as ex:  # noqa: BLE001
                self.noise[b] = {"s": 1.0, "f": 5.0, "sigma_pix": float(np.nanmedian(e)), "sm_ratio": 0.58,
                                 "n_patches": 0, "n_ap": 0, "error": str(ex)}

    def _psf(self, arr):
        idx = C.select_stars(self.cat)
        if len(idx) < MIN_STARS:
            return None, len(idx)
        saved = V.C.select_stars
        try:
            # reuse v2core.build_psf's stacking with a lower star minimum
            stamps_psf, n = _build_psf_min(self.cell, self.cat, arr, MIN_STARS)
        finally:
            V.C.select_stars = saved
        return stamps_psf, n

    @staticmethod
    def _borrowed_noise(cache_dir, b):
        files = sorted(glob.glob(str(Path(cache_dir) / "ctx_*.json"))) if cache_dir else []
        vals = [json.loads(Path(f).read_text())["noise"].get(b) for f in files]
        vals = [v for v in vals if v]
        if not vals:
            return None
        return {k: float(np.median([v[k] for v in vals])) for k in ("s", "f", "sm_ratio")}

    @staticmethod
    def _borrowed(cache_dir):
        out = {}
        files = sorted(glob.glob(str(Path(cache_dir) / "ctx_*.npz"))) if cache_dir else []
        if not files:
            return out
        zs = [np.load(f) for f in files]
        for b in list(V.BANDS) + ["stack"]:
            arrs = [z[b] for z in zs if b in z.files]
            if arrs:
                p = np.median(np.array(arrs), 0)
                out[b] = p / p.sum()
        return out


def _build_psf_min(cell, cat, arr, nmin, half=V.PSF_HALF):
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
        st = ndimage.shift(c, (big - my, big - mx), order=3, mode="nearest")[6:-6, 6:-6]
        f = st[np.hypot(*np.mgrid[-half:half + 1, -half:half + 1]) <= 12].sum()
        if np.isfinite(f) and f > 0:
            stamps.append(st / f)
    if len(stamps) < nmin:
        return None, len(stamps)
    psf = np.median(np.array(stamps), 0)
    rr = np.hypot(*np.mgrid[-half:half + 1, -half:half + 1])
    psf = np.where(rr <= half, psf, 0.0)
    psf = np.where((rr > 5) & (psf < 0), 0.0, psf)
    return (psf / psf.sum()).astype(np.float64), len(stamps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz")
    ap.add_argument("--catalogue")
    ap.add_argument("--label", type=int)
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--T", type=float, default=1000.0)
    ap.add_argument("--Tc", type=float, default=500.0)
    ap.add_argument("--psf", help="per-band PSF npz (psf_cell_stars.py build) that overrides the cutout PSF")
    a = ap.parse_args()
    cat = C.load_catalogue(a.catalogue)
    ctx = WideContext(a.npz, cat, a.label, a.cache)
    if a.psf:
        z = np.load(a.psf)
        for b in list(ctx.psf):
            if b in z.files:
                ctx.psf[b] = z[b].astype(np.float64)
                ctx.psf_info[b] = {"kind": "own-cell empirical (%s)" % Path(a.psf).name, "n_stars": None,
                                   "fwhm_as": V.psf_fwhm(ctx.psf[b])}
    cl = ctx.cell
    sig = {b: ctx.psf_info[b]["fwhm_as"] / 2.355 / V.PIX for b in ctx.psf_info}
    r1 = C.process_host(cl, ctx.x, ctx.y, sig) or {"status": "none"}
    arcs = r1.get("arcs", [])
    cuts = json.loads((ROOT / "calibration" / "cuts.json").read_text())["cuts"]
    p1 = any(select_cuts.passes(arc, cuts) for arc in arcs)
    casc = V.cascade(ctx, ctx.x, ctx.y)          # D7: stage 1 (v2.1 fit) and, if gated, the 5-jitter ensemble
    r2 = casc["stage1"]
    d2 = V.decide_cascade(casc)
    rec = {"key": Path(a.npz).stem, "label": a.label, "npz": a.npz, "verified": False,
           "centre_in_cutout": [ctx.x, ctx.y], "n_stars_in_cutout": ctx.n_stars_in_cutout,
           "err_kind": cl.err_kind, "psf_info": ctx.psf_info, "noise": ctx.noise,
           "v1": {"status": r1.get("status"), "passes_v1": p1, "n_arcs_geom": len(arcs),
                  "arcs": [{k: arc.get(k) for k in ("radius", "sn_int", "az_extent", "tang_len", "rad_width", "n_bands")}
                           for arc in arcs]},
           "v2_decision": d2, "version": V.VERSION, "gated": casc["gated"], "ensemble": casc["ensemble"], "res": r2}
    with open(a.out, "a") as fh:
        fh.write(json.dumps(rec, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)) + "\n")
    ch = r2.get("checks", {})
    print(json.dumps({"key": rec["key"], "err": sorted(set(cl.err_kind.values())),
                      "psf": sorted({v["kind"] for v in ctx.psf_info.values()}), "n_stars": ctx.n_stars_in_cutout,
                      "noise_s_f": {b: (round(v["s"], 2), round(v["f"], 2), v.get("n_patches")) for b, v in ctx.noise.items()},
                      "v1": rec["v1"], "v2": {"status": r2.get("status"), "score": r2.get("score"),
                                              "theta_e": r2.get("theta_e"), "theta_e_sigma": r2.get("theta_e_sigma"),
                                              "decision": d2, "gated": casc["gated"],
                                              "ensemble": {k: v for k, v in (casc["ensemble"] or {}).items()
                                                           if k not in ("scores", "theta_es", "jitters")}},
                      "checks": ch}, default=str, indent=1))


if __name__ == "__main__":
    main()
