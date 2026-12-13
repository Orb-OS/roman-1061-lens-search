"""Lens-host prior for detector v3: rank a cell's hosts so v2.1 (~45 s per host) runs on the top N only.

Features per host (v2 host list: is_extended, finite F146 kron AB <= 23, 12" box inside the cell):
  m146  F146 kron AB (catalogue)                       luminosity proxy (lensing cross-section ~ sigma^4 ~ L, via
                                                       Faber-Jackson; UNVERIFIED as applied here)
  c1    F062 - F158 and c2 F106 - F213, 0.5"-radius aperture colours after full 2D PSF cross-convolution with the
        cell's empirical PSFs (pair (b, r): b (*) PSF_r vs r (*) PSF_b), local background from a clipped 4-5.5"
        annulus                                        early-type / red-sequence indicator
  lr50  ln fluxfrac_radius_50 (catalogue, arcsec)      size
Score = wm * z(-m146) + wc * (z(c1) + z(c2)) / 2 + ws * z(lr50), z = (x - median) / (1.4826 MAD) over the FIELD
host population (pooled local cells). The weights come from a fixed menu (WEIGHTS) chosen by rule P1 in
PREDECLARATION_v3.md (leave-one-out on the ECLIPSE deflector hosts). Literature basis for the menu: SLACS and SL2S
deflectors are massive, luminous early-type (red) galaxies (Bolton et al. 2006/2008; Gavazzi et al. 2012) and the
Euclid Q1 strong lenses are dominated by massive ellipticals (Euclid Collaboration 2025) - cited from memory,
UNVERIFIED offline; the menu encodes only "bright", "red" and "large", never a number taken from those papers.

  python hostprior.py --data DIR [DIR ...] --cache DIR --out FILE.jsonl [--cells ...]   (field features per cell)
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3core as W          # noqa: E402
import v2core as V          # noqa: E402
import eclipse_hosts as EH  # noqa: E402

AP_R = 0.5
BG_R = (4.0, 5.5)
HALF = 109
COLS = (("c1", "f062", "f158"), ("c2", "f106", "f213"))
WEIGHTS = {"w_m": (1, 0, 0), "w_c": (0, 1, 0), "w_mc": (1, 1, 0), "w_mcs": (1, 1, 0.5), "w_mcs1": (1, 1, 1),
           "w_m2c": (2, 1, 0), "w_mc2": (1, 2, 0)}
TIE_ORDER = ["w_mc", "w_mcs", "w_mcs1", "w_m2c", "w_mc2", "w_m", "w_c"]     # rule P1 ties


def _cut(arr, x, y, half=HALF):
    xi, yi = int(round(float(x))), int(round(float(y)))
    ny, nx = arr.shape
    if xi - half < 0 or yi - half < 0 or xi + half + 1 > nx or yi + half + 1 > ny:
        return None, None
    return arr[yi - half:yi + half + 1, xi - half:xi + half + 1].astype(np.float64), (float(x) - (xi - half),
                                                                                     float(y) - (yi - half))


def colours(img, psf, x, y):
    """Cross-convolved aperture colours (mag) at (x, y) of the image dict; None where not measurable."""
    out = {}
    for name, b, r in COLS:
        cb, cen = _cut(img[b], x, y)
        cr, _ = _cut(img[r], x, y)
        if cb is None or cr is None or not (np.isfinite(cb).all() and np.isfinite(cr).all()):
            out[name] = None
            continue
        n = cb.shape[0]
        yy, xx = np.mgrid[0:n, 0:n]
        R = np.hypot(xx - cen[0], yy - cen[1]) * V.PIX
        fl = []
        for a, p in ((cb, psf[r]), (cr, psf[b])):
            v = a[(R > BG_R[0]) & (R < BG_R[1])]
            for _ in range(5):
                m = np.median(v)
                s = 1.4826 * np.median(np.abs(v - m))
                v = v[(v < m + 2.5 * s) & (v > m - 4 * s)]
            cv = W.conv_same(a - np.median(v), p)
            fl.append(cv[R <= AP_R].sum())
        out[name] = float(-2.5 * np.log10(fl[0] / fl[1])) if fl[0] > 0 and fl[1] > 0 else None
    return out


def field_features(ctx):
    """Features of every v2 host of a loaded cell (v2core.CellContext) whose 12" box lies inside the cell."""
    cat = ctx.cat
    idx = EH.select_hosts_v2(cat)
    rows = []
    for i in idx:
        x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
        c = colours(ctx.cell.img, ctx.psf, x, y)
        if c["c1"] is None and c["c2"] is None:
            continue
        rows.append({"cell": ctx.name, "label": int(cat["label"][i]), "x": x, "y": y, "ra": float(cat["ra"][i]),
                     "dec": float(cat["dec"][i]), "m146": float(cat["kron_abmag"][i]),
                     "r50": float(cat["fluxfrac_radius_50"][i]), "ell": float(cat["ellipticity"][i]), **c})
    return rows


def arrays(rows):
    f = lambda k: np.array([r[k] if r.get(k) is not None else np.nan for r in rows], float)   # noqa: E731
    return {"m146": f("m146"), "c1": f("c1"), "c2": f("c2"), "lr50": np.log(np.clip(f("r50"), 1e-3, None))}


def standardiser(ref):
    st = {}
    for k, v in ref.items():
        v = v[np.isfinite(v)]
        med = float(np.median(v))
        st[k] = (med, float(1.4826 * np.median(np.abs(v - med))) or 1.0)
    return st


def score(feats, st, w):
    z = {k: (feats[k] - st[k][0]) / st[k][1] for k in feats}
    zc = np.nanmean(np.vstack([z["c1"], z["c2"]]), 0)
    zc = np.where(np.isfinite(zc), zc, 0.0)
    zl = np.where(np.isfinite(z["lr50"]), z["lr50"], 0.0)
    return w[0] * (-z["m146"]) + w[1] * zc + w[2] * zl


def percentile_in(field_scores, s):
    """Fraction of field hosts scoring strictly above s (0 = top of the field)."""
    return float((field_scores > s).mean())


def choose_weights(field, ecl):
    """Rule P1 (PREDECLARATION_v3.md A4): the menu entry with the smallest mean top-fraction over the ECLIPSE hosts
    (ties by TIE_ORDER). Returns the chosen name, the per-entry mean top-fraction, every host's top-fraction per entry,
    and the leave-one-out result (rule P1 re-run without each host, applied to that host)."""
    st = standardiser(field)
    fs = {n: score(field, st, w) for n, w in WEIGHTS.items()}
    es = {n: score(ecl, st, w) for n, w in WEIGHTS.items()}
    tops = {n: [percentile_in(fs[n], s) for s in es[n]] for n in WEIGHTS}
    mean = {n: float(np.mean(v)) for n, v in tops.items()}

    def best(excl):
        m = {n: np.mean([t for j, t in enumerate(tops[n]) if j != excl]) for n in WEIGHTS}
        return sorted(WEIGHTS, key=lambda n: (m[n], TIE_ORDER.index(n)))[0]

    n = len(next(iter(tops.values())))
    loo = [{"held_out": j, "chosen": best(j), "top_fraction": tops[best(j)][j]} for j in range(n)]
    return best(None), mean, tops, loo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--cells", nargs="*")
    a = ap.parse_args()
    import bright_topup as BT
    cells = BT.cells_with_coadds(a.data)
    done = set()
    if Path(a.out).exists():
        done = {json.loads(l)["cell"] for l in Path(a.out).read_text().splitlines() if l.strip()}
    for cell, d in sorted(cells.items()):
        if (a.cells and cell not in a.cells) or cell in done:
            continue
        t0 = time.time()
        ctx = V.CellContext(d, cell, cache_dir=a.cache)
        rows = field_features(ctx)
        with open(a.out, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(cell, len(rows), "hosts, %.0f s" % (time.time() - t0), W.psf_kinds(ctx), flush=True)
        del ctx


if __name__ == "__main__":
    main()
