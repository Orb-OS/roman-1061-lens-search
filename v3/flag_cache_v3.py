"""Coadd-free cache of everything v3 needs to score the empirical-PSF field flags, captured from the full L3 coadds
before they are deleted, plus the loader that serves it to v3 unchanged.

Per cell (<root>/<cell>/):
  cell.npz   psf_<band> exactly as v2core.CellContext holds them (its ctx_<cell> cache in --cache, built by
             CellContext's recipe, seed 20261213), and f158_full: the whole F158 image, which v3's parity annotation
             samples sky blocks from (the only whole-cell read in v3; not an ensemble member, kept so the record is
             reproduced exactly).
  cell.json  noise, psf_info (CellContext), v1_sig_px (cell.measure_psf star-moment FWHM, as score_flags_v3 and
             training compute it), cell_shape, pix, bands, catalogue name, coadd provenance, ctx cache sha256.
  <cell>_<label>.npz  data and err in every band (<band>, err_<band>) plus stack, in the batch_cutouts.run_single
             (err_half=219) layout (439 px), and stack_err; float32 copies of the coadd pixels. Near a cell edge the
             window is clipped to the cell (batch_cutouts would refuse it); x0, y0 record the window origin.
  flags.json per flag: label, x, y (catalogue centroid as in the search json / ranked_v22), window x0 y0 nx ny,
             catalogue kron_abmag and fluxfrac_radius_50, and the full-coadd prior colours (reference values).
  the cell's F146 catalogue parquet (copied).
<root>/SHA256SUMS covers every file.

Loader: load(root, cell) -> CachedCell; .context(label) -> a CellContext stand-in whose .cell serves
cell.Cell.cutout's exact semantics (bounds against the full cell shape, then the slice) from the window, so
v3core.process, run_v3.v1_score, add_sigs_v3.signatures and hostprior.colours run on it unchanged. Any read
outside the cached window raises (never silently padded).

  python flag_cache_v3.py capture --data DIR --cell C --search SEARCH.json --cache V2WORK --out ROOT
  python flag_cache_v3.py check   --data DIR --cell C --label L --cache V2WORK --root ROOT [--out JSON]
  python flag_cache_v3.py sums    --root ROOT
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3core as W          # noqa: E402  (sets the v2 / experiment import paths)
import v2core as V          # noqa: E402
import hostprior as HP      # noqa: E402

C = V.C
ERR_HALF = 219              # batch_cutouts.run_single(err_half=219): 439 px
FULL_BAND = "f158"          # v3core.PARITY_BAND


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clip_window(x, y, half, shape):
    xi, yi = int(round(float(x))), int(round(float(y)))
    ny, nx = shape
    x0, y0 = max(0, xi - half), max(0, yi - half)
    x1, y1 = min(nx, xi + half + 1), min(ny, yi + half + 1)
    return x0, x1, y0, y1


# --------------------------------------------------------------------------------------------------- loader
class BoxArray:
    """A window of a cell-sized array that answers .shape and 2-D slicing in CELL pixel coordinates."""

    def __init__(self, arr, x0, y0, shape):
        self.a, self.x0, self.y0, self.shape = arr, int(x0), int(y0), tuple(shape)
        self.dtype = arr.dtype
        self.ndim = 2

    def __getitem__(self, k):
        if not (isinstance(k, tuple) and len(k) == 2 and all(isinstance(s, slice) for s in k)):
            raise TypeError("BoxArray serves 2-D slices only")
        (ys, xs) = k
        if ys.step not in (None, 1) or xs.step not in (None, 1):
            raise TypeError("BoxArray serves unit-step slices only")
        y0, y1 = ys.start or 0, self.shape[0] if ys.stop is None else ys.stop
        x0, x1 = xs.start or 0, self.shape[1] if xs.stop is None else xs.stop
        by0, by1, bx0, bx1 = y0 - self.y0, y1 - self.y0, x0 - self.x0, x1 - self.x0
        if by0 < 0 or bx0 < 0 or by1 > self.a.shape[0] or bx1 > self.a.shape[1] or y0 < 0 or x0 < 0:
            raise ValueError("read outside the cached window: y %d:%d x %d:%d (window origin %d,%d size %s)"
                             % (y0, y1, x0, x1, self.x0, self.y0, self.a.shape))
        return self.a[by0:by1, bx0:bx1]

    def __array__(self, *a, **k):
        raise ValueError("whole-cell read of a cached window")


class CachedCellArrays:
    """cell.Cell stand-in: img/err/stack/stack_err as BoxArrays; F158 img is the real whole image (parity)."""

    def __init__(self, z, f158_full, w, meta):
        sh = tuple(meta["cell_shape"])
        self.cell = meta["cell"]
        self.pix = float(meta["pix"])
        self.shape = sh
        self.img, self.err = {}, {}
        for b in meta["bands"]:
            self.img[b] = f158_full if b == FULL_BAND else BoxArray(z[b], w["x0"], w["y0"], sh)
            self.err[b] = BoxArray(z["err_" + b], w["x0"], w["y0"], sh)
        self.stack = BoxArray(z["stack"], w["x0"], w["y0"], sh)
        self.stack_err = BoxArray(z["stack_err"], w["x0"], w["y0"], sh)

    def cutout(self, arr, x, y, half_px):          # cell.Cell.cutout, verbatim semantics
        xi, yi = int(round(float(x))), int(round(float(y)))
        ny, nx = arr.shape
        x0, x1, y0, y1 = xi - half_px, xi + half_px + 1, yi - half_px, yi + half_px + 1
        if x0 < 0 or y0 < 0 or x1 > nx or y1 > ny:
            return None, None
        return np.array(arr[y0:y1, x0:x1]), (float(x) - x0, float(y) - y0)


class CachedContext:
    """v2core.CellContext stand-in for one cached flag."""

    def __init__(self, cc, label):
        w = cc.flags[int(label)]
        z = np.load(cc.root / cc.name / ("%s_%d.npz" % (cc.name, int(label))))
        self.cell = CachedCellArrays(z, cc.f158_full, w, cc.meta)
        self.name = cc.name
        self.bands = list(cc.meta["bands"])
        self.psf = cc.psf
        self.psf_info = cc.meta["psf_info"]
        self.noise = cc.meta["noise"]
        self.flag = w
        self.x, self.y = float(w["x"]), float(w["y"])
        self.v1_sig_px = cc.meta["v1_sig_px"]
        self.load_seconds = 0.0


class CachedCell:
    def __init__(self, root, cell):
        self.root, self.name = Path(root), cell
        d = self.root / cell
        self.meta = json.loads((d / "cell.json").read_text())
        z = np.load(d / "cell.npz")
        self.psf = {k[4:]: z[k] for k in z.files if k.startswith("psf_")}
        self.f158_full = z["f158_full"]
        self.flags = {int(f["label"]): f for f in json.loads((d / "flags.json").read_text())["flags"]}
        bad = {b: i.get("kind") for b, i in self.meta["psf_info"].items() if i.get("kind") != "empirical"}
        if bad:
            raise ValueError("non-empirical PSF in cache %s: %s" % (cell, bad))

    def context(self, label):
        return CachedContext(self, label)


def load(root, cell):
    return CachedCell(root, cell)


def cells_in(root):
    return sorted(p.parent.name for p in Path(root).glob("*/cell.json"))


# --------------------------------------------------------------------------------------------------- capture
def capture(a):
    t0 = time.time()
    ctx = V.CellContext(a.data, a.cell, cache_dir=a.cache)
    cl = ctx.cell
    bad = {b: i.get("kind") for b, i in ctx.psf_info.items() if i.get("kind") != "empirical"}
    if bad:
        raise SystemExit("non-empirical PSF in %s: %s (not cached)" % (a.cell, bad))
    out = Path(a.out) / a.cell
    out.mkdir(parents=True, exist_ok=True)
    psf1 = C.measure_psf(cl, ctx.cat, {**cl.img, "stack": cl.stack})
    sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / cl.pix for b, v in psf1.items()}
    cache = Path(a.cache) / ("ctx_%s" % a.cell)
    np.savez_compressed(out / "cell.npz", **{"psf_" + b: p for b, p in ctx.psf.items()}, f158_full=cl.img[FULL_BAND])
    shutil.copy2(cl.catfile, out / Path(cl.catfile).name)
    meta = {"cell": a.cell, "cell_shape": list(cl.shape), "pix": cl.pix, "bands": ctx.bands,
            "noise": ctx.noise, "psf_info": ctx.psf_info, "v1_sig_px": sig, "measure_psf": psf1,
            "catalogue": Path(cl.catfile).name, "provenance": cl.prov,
            "ctx_cache": {"json": str(cache.with_suffix(".json")), "json_sha256": sha(cache.with_suffix(".json")),
                          "npz": str(cache.with_suffix(".npz")), "npz_sha256": sha(cache.with_suffix(".npz"))},
            "source_data_dir": a.data, "err_half": ERR_HALF, "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                          time.gmtime())}
    (out / "cell.json").write_text(json.dumps(meta, indent=1, default=str))
    hosts = [h for h in json.loads(Path(a.search).read_text())["hosts"] if h.get("passes_v1")]
    lab2i = {int(l): i for i, l in enumerate(ctx.cat["label"])}
    flags, bad_px = [], []
    for h in hosts:
        x, y, lab = float(h["x"]), float(h["y"]), int(h["label"])
        x0, x1, y0, y1 = clip_window(x, y, ERR_HALF, cl.shape)
        arrs = {}
        for b in ctx.bands:
            arrs[b] = np.ascontiguousarray(cl.img[b][y0:y1, x0:x1])
            arrs["err_" + b] = np.ascontiguousarray(cl.err[b][y0:y1, x0:x1])
        arrs["stack"] = np.ascontiguousarray(cl.stack[y0:y1, x0:x1])
        arrs["stack_err"] = np.ascontiguousarray(cl.stack_err[y0:y1, x0:x1])
        p = out / ("%s_%d.npz" % (a.cell, lab))
        np.savez_compressed(p, **arrs)
        z = np.load(p)                                  # read-back: bit-identical to the coadd window
        for k, v in arrs.items():
            if not np.array_equal(z[k], v, equal_nan=True) or z[k].dtype != v.dtype:
                bad_px.append("%d:%s" % (lab, k))
        i = lab2i.get(lab)
        col = HP.colours(cl.img, ctx.psf, x, y)
        flags.append({"label": lab, "key": "%s_%d" % (a.cell, lab), "x": x, "y": y, "x0": x0, "y0": y0,
                      "nx": x1 - x0, "ny": y1 - y0, "clipped": (x1 - x0, y1 - y0) != (2 * ERR_HALF + 1,) * 2,
                      "kron_abmag": float(ctx.cat["kron_abmag"][i]) if i is not None else None,
                      "fluxfrac_radius_50": float(ctx.cat["fluxfrac_radius_50"][i]) if i is not None else None,
                      "prior_colours_fullcoadd": col, "mag_f146_search": h.get("mag_f146")})
    (out / "flags.json").write_text(json.dumps({"cell": a.cell, "search": a.search, "n": len(flags),
                                                "flags": flags}, indent=1, default=str))
    # checks against the live CellContext
    cc = load(a.out, a.cell)
    chk = {"psf_equal": {b: bool(np.array_equal(cc.psf[b], ctx.psf[b])) for b in ctx.psf},
           "f158_full_equal": bool(np.array_equal(cc.f158_full, cl.img[FULL_BAND], equal_nan=True)),
           "flag_pixels_bit_identical": not bad_px, "bad": bad_px, "n_flags": len(flags),
           "n_clipped": sum(f["clipped"] for f in flags)}
    colm = []
    for f in flags:                                     # prior colours through the loader == full coadd
        cx = cc.context(f["label"])
        c2 = HP.colours(cx.cell.img, cx.psf, f["x"], f["y"])
        colm.append(c2 == f["prior_colours_fullcoadd"])
    chk["prior_colours_equal_all"] = all(colm)
    chk["seconds"] = time.time() - t0
    (out / "capture_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps({"cell": a.cell, **chk}), flush=True)
    write_sums(a.out)


def write_sums(root):
    root = Path(root)
    lines = ["%s  %s" % (sha(p), p.relative_to(root).as_posix())
             for p in sorted(root.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (root / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("ascii"))   # LF: sha256sum -c


# --------------------------------------------------------------------------------------------------- check
def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not str(k).startswith(("seconds", "load_seconds", "fit_seconds"))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def diffs(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append("%s/%s: only in %s" % (path, k, "full" if k in a else "cache"))
            else:
                out += diffs(a[k], b[k], "%s/%s" % (path, k))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append("%s: len %d vs %d" % (path, len(a), len(b)))
        else:
            for i, (u, v) in enumerate(zip(a, b)):
                out += diffs(u, v, "%s[%d]" % (path, i))
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True):
            out.append("%s: array differs" % path)
    else:
        same = (a == b) or (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b))
        if not same:
            out.append("%s: %r vs %r" % (path, a, b))
    return out


def v3_inputs(ctx, x, y, sig):
    import run_v3 as RV
    import add_sigs_v3 as AS
    cl = ctx.cell
    return {"stage1": W.process(ctx, x, y), "v1": RV.v1_score(cl, x, y, sig, RV.v1_cuts()),
            "prior_colours": HP.colours(cl.img, ctx.psf, x, y), "sigs": AS.signatures(ctx, x, y)}


def check(a):
    """The same flag's v3 inputs from the full coadds (CellContext) and from the cache; every field compared exactly
    (timings excluded)."""
    t0 = time.time()
    cc = load(a.root, a.cell)
    cx = cc.context(a.label)
    x, y = cx.x, cx.y
    tA = time.time()
    B = _strip(json.loads(json.dumps(v3_inputs(cx, x, y, cx.v1_sig_px), default=lambda v: v.item()
                                     if hasattr(v, "item") else str(v))))
    tB = time.time() - tA
    ctx = V.CellContext(a.data, a.cell, cache_dir=a.cache)
    psf1 = C.measure_psf(ctx.cell, ctx.cat, {**ctx.cell.img, "stack": ctx.cell.stack})
    sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / ctx.cell.pix for b, v in psf1.items()}
    A = _strip(json.loads(json.dumps(v3_inputs(ctx, x, y, sig), default=lambda v: v.item()
                                     if hasattr(v, "item") else str(v))))
    d = diffs(A, B)
    out = {"cell": a.cell, "label": a.label, "x": x, "y": y, "identical": not d, "n_diffs": len(d), "diffs": d[:50],
           "sig_equal": sig == cx.v1_sig_px, "cache_seconds": tB, "seconds": time.time() - t0,
           "compared": "v3core.process stage-1 record (incl. colour channel, rival, parity), run_v3.v1_score, "
                       "hostprior.colours, add_sigs_v3.signatures; timings (keys starting seconds) excluded",
           "summary": {"score": A["stage1"].get("score"), "s2": A["sigs"].get("s2_tang_sn"),
                       "s4": A["sigs"].get("s4_h0_tang"), "v1_max_sn_int": A["v1"].get("max_sn_int")}}
    print(json.dumps(out, indent=1), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--data", required=True)
    c.add_argument("--cell", required=True)
    c.add_argument("--search", required=True)
    c.add_argument("--cache", required=True)
    c.add_argument("--out", required=True)
    k = sub.add_parser("check")
    k.add_argument("--data", required=True)
    k.add_argument("--cell", required=True)
    k.add_argument("--label", type=int, required=True)
    k.add_argument("--cache", required=True)
    k.add_argument("--root", required=True)
    k.add_argument("--out")
    s = sub.add_parser("sums")
    s.add_argument("--root", required=True)
    a = ap.parse_args()
    if a.cmd == "capture":
        capture(a)
    elif a.cmd == "check":
        check(a)
    else:
        write_sums(a.root)


if __name__ == "__main__":
    main()
