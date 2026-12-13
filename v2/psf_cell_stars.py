"""Own-cell empirical PSF from ranged-read star stamps (step 4, L013749 in 054m53x61y64), with no whole coadds.

  python psf_cell_stars.py list  --cat F146_CAT.parquet --cell CELL --out stars.json [--n 30]
      Stars as cell.select_stars (point-like, F146 18-22, nn > 2"), excluding the image edges, sorted by F146.
      Writes the star keys (CELL_label) for batch_cutouts.py --single.
  python psf_cell_stars.py build --cat F146_CAT.parquet --cell CELL --stars stars.json --npz-dir DIR --out psf_CELL.npz
      Each star NPZ is the 167x167 review cutout centred on round(x), round(y) (cell.Cell.cutout convention).
      Per band and the stack, it applies v2core.build_psf's estimator: local sky from r > PSF_HALF, 4 centroid
      iterations, cubic recentring, flux normalisation inside r <= 12 px, median, 80th-percentile outlier cut,
      truncation and renormalisation. At least 8 stars are needed per band. Writes the npz (per-band keys, as the
      ctx_<cell>.npz cache) and a sidecar <out>.json listing the stars used and SHA-256 of the npz and of every
      input stamp.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

import v2core as V

C = V.C


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_cat(p):
    return C.load_catalogue(p)


def cmd_list(a):
    cat = read_cat(a.cat)
    idx = C.select_stars(cat)
    edge = 100                                      # a 167-px review cutout needs 84 px
    ok = [i for i in idx if edge < cat["x_centroid"][i] < 5000 - edge and edge < cat["y_centroid"][i] < 5000 - edge]
    ok = sorted(ok, key=lambda i: cat["kron_abmag"][i])[:a.n]
    stars = [{"key": "%s_%d" % (a.cell, int(cat["label"][i])), "label": int(cat["label"][i]),
              "x": float(cat["x_centroid"][i]), "y": float(cat["y_centroid"][i]),
              "mag_f146": float(cat["kron_abmag"][i])} for i in ok]
    Path(a.out).write_text(json.dumps({"cell": a.cell, "cat": str(a.cat), "cat_sha256": sha(a.cat),
                                       "n_select_stars": int(len(idx)), "stars": stars}, indent=1))
    print(len(idx), "select_stars;", len(stars), "listed ->", a.out)


def stamp_psf(stamps_cen, half=V.PSF_HALF):
    """v2core.build_psf's estimator on pre-cut stamps: list of (array, (cx, cy) sub-pixel centre in the array)."""
    big = half + 6
    out = []
    for arr, (cx, cy) in stamps_cen:
        ix, iy = int(round(cx)), int(round(cy))
        c = arr[iy - big:iy + big + 1, ix - big:ix + big + 1]
        if c.shape != (2 * big + 1, 2 * big + 1) or not np.isfinite(c).all():
            out.append(None)
            continue
        c = c.astype(np.float64)
        yy, xx = np.mgrid[0:2 * big + 1, 0:2 * big + 1]
        c = c - np.median(c[np.hypot(xx - big, yy - big) > half])
        mx, my = big + (cx - ix), big + (cy - iy)
        for _ in range(4):
            w = np.clip(c, 0, None) * (np.hypot(xx - mx, yy - my) < 4)
            if w.sum() <= 0:
                break
            mx, my = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
        sh = ndimage.shift(c, (big - my, big - mx), order=3, mode="nearest")
        st = sh[6:-6, 6:-6]
        f = st[np.hypot(*np.mgrid[-half:half + 1, -half:half + 1]) <= 12].sum()
        out.append(st / f if np.isfinite(f) and f > 0 else None)
    good = [s for s in out if s is not None]
    if len(good) < 8:
        return None, len(good), [s is not None for s in out], None
    S = np.array(good)
    med = np.median(S, 0)
    d = np.array([np.abs(s - med).sum() for s in S])
    keep = d <= np.percentile(d, 80)
    psf = np.median(S[keep], 0)
    rr = np.hypot(*np.mgrid[-half:half + 1, -half:half + 1])
    psf = np.where(rr <= half, psf, 0.0)
    psf = np.where((rr > 5) & (psf < 0), 0.0, psf)
    psf /= psf.sum()
    used = [s is not None for s in out]
    kept_idx = [k for k, u in enumerate(used) if u]
    kept = [kept_idx[j] for j in range(len(kept_idx)) if keep[j]]
    return psf, int(keep.sum()), used, kept


def cmd_build(a):
    meta = json.loads(Path(a.stars).read_text())
    stamps, srcs = [], []
    for s in meta["stars"]:
        p = Path(a.npz_dir) / (s["key"] + ".npz")
        if not p.exists():
            p2 = list(Path(a.npz_dir).rglob(s["key"] + ".npz"))
            p = p2[0] if p2 else None
        if p is None:
            continue
        z = np.load(p)
        n0 = z["stack"].shape[0]
        # NPZ centre pixel n0//2 is round(x), round(y); sub-pixel offset from the catalogue
        cx = n0 // 2 + (s["x"] - round(s["x"]))
        cy = n0 // 2 + (s["y"] - round(s["y"]))
        stamps.append(({b: z[b] for b in z.files}, (cx, cy)))
        srcs.append({**s, "npz": str(p), "npz_sha256": sha(p)})
    psf, info = {}, {}
    for b in list(V.BANDS) + ["stack"]:
        sc = [(d[b], cen) for d, cen in stamps if b in d]
        p, n, used, kept = stamp_psf(sc)
        if p is None:
            info[b] = {"kind": "FAILED (<8 usable stars)", "n_stars": n}
            continue
        psf[b] = p
        have = [s for (d, _), s in zip(stamps, srcs) if b in d]
        info[b] = {"kind": "empirical (own cell, ranged-read star stamps)", "n_stars": n,
                   "fwhm_as": V.psf_fwhm(p), "stars_kept": [have[k]["key"] for k in kept]}
    np.savez(a.out, **psf)
    side = {"cell": a.cell, "psf_npz": str(a.out), "psf_npz_sha256": sha(a.out), "psf_half": V.PSF_HALF,
            "estimator": "v2core.build_psf (applied to pre-cut stamps)", "psf_info": info,
            "stars_available": len(stamps), "stars": srcs, "star_list": str(a.stars),
            "star_list_sha256": sha(a.stars), "v2core_sha256": sha(Path(V.__file__))}
    Path(str(a.out)[:-4] + ".json").write_text(json.dumps(side, indent=1))
    print(json.dumps({b: {k: v for k, v in i.items() if k != "stars_kept"} for b, i in info.items()}, indent=1))
    print("psf sha256", side["psf_npz_sha256"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("list")
    l.add_argument("--cat", required=True)
    l.add_argument("--cell", required=True)
    l.add_argument("--out", required=True)
    l.add_argument("--n", type=int, default=30)
    b = sub.add_parser("build")
    b.add_argument("--cat", required=True)
    b.add_argument("--cell", required=True)
    b.add_argument("--stars", required=True)
    b.add_argument("--npz-dir", required=True)
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_list(a) if a.cmd == "list" else cmd_build(a)


if __name__ == "__main__":
    main()
