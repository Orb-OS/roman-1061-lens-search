"""'More like these' search over the host population (Ops, 11 Dec; research addition N5, first member, no installs).

A linear embedding, NOT self-supervised learning: PCA of PSF-matched, host-subtracted, noise-normalised 5-band stamps,
fitted with all 8 dihedral copies of each stamp so that the basis does not prefer an orientation. Similarity between
two hosts is the best cosine over the 8 dihedral transforms of one of them.

Stamp (per host, per band b):
  1. 97 x 97 px cutout (0.055"/px, so +-2.64"; L3 coadd pixel scale 0.0549835"/px from meta.wcsinfo, as cell.PIX),
     background = clipped median of the stamp border;
  2. PSF matching by exact cross-convolution: band b is convolved with every OTHER band's empirical PSF (v2core
     build_psf, positive-clipped, unit sum: ports/crossconv.positive_unit), so all five bands carry the same
     PSF_f062 (*) PSF_f106 (*) PSF_f146 (*) PSF_f158 (*) PSF_f213. This costs resolution (the common PSF is broader than
     any one band) and is the price of exactness without deconvolution;
  3. host subtraction: an elliptical (catalogue q, PA) profile of the 30th percentile in 1-px annuli. A low percentile
     follows the host where an arc covers part of an annulus; a complete Einstein ring is partly removed (stated limit);
  4. S/N units: divided by the per-band err cutout propagated through the same kernels (rms of the kernel) and
     compressed with asinh(x / 3); binned 2 x 2 to 48 x 48 (11,520 numbers per host).
Seeds: the scorable, extended ECLIPSE hosts (local coadds and ranged-read cutouts; known_v3.py --stamps). Report: each
ECLIPSE host's top-fraction among the field hosts when ranked by mean similarity to the OTHER ECLIPSE seeds
(leave-one-out). Injection seeds (rendered inject_v3 arcs) are a later step, not built here.

A torch version would add (later, needs the install and a separate yes): a learned, non-linear encoder (SimCLR/BYOL)
trained with augmentations drawn from the err maps, so similarity follows arc morphology rather than pixel variance;
rotation invariance by construction instead of the 8-copy maximum; a linear probe trained on ECLIPSE + injections; and
the CNN's own penultimate layer as a second embedding.

  python embed_v3.py --data DIR [DIR ...] --cache DIR --out EMB.npz [--max-fit 1500] [--seeds ECL_STAMPS.npz]
numpy + scipy only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3core as W          # noqa: E402,F401  (path setup)
import v2core as V          # noqa: E402
import eclipse_hosts as EH  # noqa: E402
from ports import crossconv as XC     # noqa: E402

HALF = 48
BIN = 2
PCTL = 30
NCOMP = 32
BANDS = ("f062", "f106", "f146", "f158", "f213")


def kernels(psf):
    """Per band: the product (convolution) of every other band's positive unit PSF."""
    pu = {b: XC.positive_unit(psf[b]) for b in BANDS}
    out = {}
    for b in BANDS:
        k = None
        for c in BANDS:
            if c != b:
                k = pu[c] if k is None else fftconvolve(k, pu[c])
        out[b] = k / k.sum()
    return out


def _cut(a, x, y, half):
    xi, yi = int(round(x)), int(round(y))
    ny, nx = a.shape
    if xi - half < 0 or yi - half < 0 or xi + half + 1 > nx or yi + half + 1 > ny:
        return None
    return a[yi - half:yi + half + 1, xi - half:xi + half + 1].astype(np.float64)


def _ell_profile_sub(img, x0, y0, q, phi):
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    dx, dy = xx - x0, yy - y0
    c, s = np.cos(phi), np.sin(phi)
    u, v = dx * c + dy * s, -dx * s + dy * c
    r = np.hypot(u, v / max(q, 0.2)).astype(int)
    model = np.zeros_like(img)
    for k in range(r.max() + 1):
        m = r == k
        if m.any():
            model[m] = np.percentile(img[m], PCTL)
    return img - model


def stamp(img, err, x, y, kers, q, phi):
    """The (5, 48, 48) feature stamp of one host, or None if any band is incomplete."""
    hw = HALF + 20                               # margin for the convolution
    out = []
    for b in BANDS:
        a, e = _cut(img[b], x, y, hw), _cut(err[b], x, y, hw)
        if a is None or e is None or not (np.isfinite(a).all() and np.isfinite(e).all()):
            return None
        border = np.r_[a[:8].ravel(), a[-8:].ravel(), a[:, :8].ravel(), a[:, -8:].ravel()]
        m = np.median(border)
        for _ in range(4):
            sd = 1.4826 * np.median(np.abs(border - m)) or 1.0
            border = border[np.abs(border - m) < 3 * sd]
            m = np.median(border)
        k = kers[b]
        cv = fftconvolve(a - m, k, mode="same")[20:-20, 20:-20]
        ev = np.sqrt(fftconvolve(e ** 2, k ** 2, mode="same"))[20:-20, 20:-20]
        c0 = (x - round(x)) + HALF, (y - round(y)) + HALF
        res = _ell_profile_sub(cv, c0[0], c0[1], q, phi)
        sn = np.arcsinh(res / np.maximum(ev, 1e-12) / 3.0)
        sn = sn[:2 * HALF, :2 * HALF].reshape(HALF, BIN, HALF, BIN).mean(axis=(1, 3))
        out.append(sn)
    return np.array(out, np.float32)


def dihedral(s):
    """The 8 dihedral copies of a (5, n, n) stamp."""
    out = []
    for k in range(4):
        r = np.rot90(s, k, axes=(1, 2))
        out += [r, r[:, :, ::-1]]
    return out


def fit_pca(stamps, ncomp=NCOMP, rng=None):
    X = np.array([d.ravel() for s in stamps for d in dihedral(s)], np.float32)
    mu = X.mean(axis=0)
    X -= mu
    rng = rng or np.random.default_rng(0)
    # randomised SVD (Halko et al.): numpy only
    G = rng.normal(size=(X.shape[1], ncomp + 16))
    Y = X @ G.astype(np.float32)
    Q, _ = np.linalg.qr(Y)
    B = Q.T.astype(np.float32) @ X
    _, sv, Vt = np.linalg.svd(B, full_matrices=False)
    return mu, Vt[:ncomp], sv[:ncomp] ** 2 / max(len(X) - 1, 1)


def embed(s, mu, basis):
    """(8, ncomp) unit vectors: the projections of the 8 dihedral copies."""
    E = np.array([(d.ravel() - mu) @ basis.T for d in dihedral(s)])
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def similarity(E_hosts, e_seed):
    """Best cosine over the 8 dihedral copies of each host against the seed's identity copy. E_hosts (n, 8, k)."""
    return (E_hosts @ e_seed[0]).max(axis=1)


def top_fraction(field_scores, s):
    return float((field_scores > s).mean())


def cell_hosts(ctx):
    cat = ctx.cat
    kers = kernels(ctx.psf)
    rows, st = [], []
    for i in EH.select_hosts_v2(cat):
        x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
        q = 1.0 - float(cat["ellipticity"][i]) if np.isfinite(cat["ellipticity"][i]) else 0.8
        phi = np.radians(float(cat["orientation_pix"][i])) if np.isfinite(cat["orientation_pix"][i]) else 0.0
        s = stamp(ctx.cell.img, ctx.cell.err, x, y, kers, q, phi)
        if s is None:
            continue
        rows.append({"cell": ctx.name, "label": int(cat["label"][i]), "x": x, "y": y,
                     "ra": float(cat["ra"][i]), "dec": float(cat["dec"][i])})
        st.append(s)
    return rows, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-fit", type=int, default=1500)
    ap.add_argument("--seeds", help="NPZ of seed stamps written by known_v3.py --stamps (ids, grades, cells, labels,"
                                    " stamps); a seed that is also a field host is removed from the field ranking")
    a = ap.parse_args()
    import bright_topup as BT
    cells = BT.cells_with_coadds(a.data)
    rows, stamps = [], []
    for cell, d in sorted(cells.items()):
        t0 = time.time()
        ctx = V.CellContext(d, cell, cache_dir=a.cache)
        if any(ctx.psf_info[b]["kind"] != "empirical" for b in BANDS if b in ctx.psf_info):
            print(cell, "skipped: non-empirical PSF", flush=True)
            continue
        r, s = cell_hosts(ctx)
        rows += r
        stamps += s
        print(cell, len(r), "hosts, %.0f s" % (time.time() - t0), flush=True)
        del ctx
    rng = np.random.default_rng(20261219)
    fit_idx = rng.choice(len(stamps), size=min(a.max_fit, len(stamps)), replace=False)
    mu, basis, var = fit_pca([stamps[i] for i in fit_idx], rng=rng)
    E = np.array([embed(s, mu, basis) for s in stamps])
    report = {"n_hosts": len(rows), "n_fit": int(len(fit_idx)), "ncomp": NCOMP, "explained_var": var.tolist()}
    seeds = []
    if a.seeds:
        key = {(r["cell"], r["label"]): j for j, r in enumerate(rows)}
        z = np.load(a.seeds, allow_pickle=True)
        for sid, g, c, l, s in zip(z["ids"], z["grades"], z["cells"], z["labels"], z["stamps"]):
            seeds.append({"id": str(sid), "grade": str(g), "e": embed(s, mu, basis), "j": key.get((str(c), int(l)))})
    loo = []
    for k, sd in enumerate(seeds):
        others = [o for m, o in enumerate(seeds) if m != k]
        if not others:
            break
        field = np.mean([similarity(E, o["e"]) for o in others], axis=0)
        own = float(np.mean([(sd["e"] @ o["e"][0]).max() for o in others]))
        excl = np.ones(len(E), bool)
        for o in seeds:
            if o["j"] is not None:
                excl[o["j"]] = False
        loo.append({"id": sd["id"], "grade": sd["grade"], "loo_top_fraction": top_fraction(field[excl], own)})
    report["eclipse_loo"] = loo
    if loo:
        t = [x["loo_top_fraction"] for x in loo]
        report["eclipse_loo_summary"] = {"n": len(t), "in_top10": int(sum(v < 0.10 for v in t)),
                                         "in_top25": int(sum(v < 0.25 for v in t)), "median": float(np.median(t))}
    np.savez_compressed(a.out, mu=mu, basis=basis, E=E.astype(np.float32),
                        cells=np.array([r["cell"] for r in rows]), labels=np.array([r["label"] for r in rows]))
    Path(a.out).with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "explained_var"}, indent=1))


if __name__ == "__main__":
    main()
