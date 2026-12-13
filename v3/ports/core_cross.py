"""Foreground-aware ranking: demote (never delete) candidate paths that cross a bright foreground-galaxy core.

Source: <ARCHIVE>/02_projects/orb-ai-rnd/roman-telescope/record-20261209/research/
        roman-overnight-20261208/hff_multifield/score.py (core_list, core_crossing, the "_screened" stable sort),
        hff_multifield/grader/REPORT.md, DETECTOR_DECISIONS.md; technique inventory #9, lesson 4.
Their finding (4 Hubble Frontier Fields, 20 reviews per field, independent grader): 7 -> 21 of 159 known macroimages,
paths within 0.30" of a confirmed cluster-member centre 46 -> 6, all four fields improved (sign test p = 0.0625;
spatial-translation null p = 0.005); at large budgets the reorder displaced some images (MACS J1149 8 -> 6 at rank
160), so the FULL queue is kept: crossing paths go to the back, in their original order.

Ported:
  core_list(images, mask)   bright, extended cores: local maxima of the first smoothed image with high-pass peak
                            > 8 sigma, and in EVERY supplied band: peak > 10 sigma above the outer-annulus background,
                            peak above the 9-16 px ring median, and >= 5 of 8 ring sectors > 2 sigma (an extended
                            galaxy, not a star or a single knot). Parameters verbatim from score.py, in pixels.
  crosses_core(path, cores, radius_px)   any core within radius_px of the polyline (their 0.30").
  rerank(rows, cores, radius_px)         stable sort by crosses_core; adds original_rank and crosses_core.
  path_from_pixels(ys, xs, cx, cy)       an azimuth-ordered polyline for a segment around a host (v1/v2 segments
                                          carry pixels, not paths): median position per azimuth bin.
UNVERIFIED: their HST grid scale is not restated here; the pixel parameters are used unchanged on Roman's 0.055"
pixels, so the angular sizes may differ from theirs. The candidate's OWN host core is excluded by the caller
(exclude_xy) because in a per-host search the arc is expected to surround it, not cross it.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def robust(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def core_list(images, mask=None, smooth=1.2, bg=12.0, peak_sig=8.0, core_sig=10.0, box=9, ring=(9, 16),
              outer=(25, 30), min_sectors=5, sector_sig=2.0):
    imgs, sigs = [], []
    for a in images:
        a = np.asarray(a, float)
        sm = gaussian_filter(np.where(np.isfinite(a), a, 0.0), smooth)
        high = sm - gaussian_filter(sm, bg)
        m = np.ones(a.shape, bool) if mask is None else mask
        sigs.append(robust(high[::4, ::4][m[::4, ::4]]))
        imgs.append(sm)
    base = imgs[0]
    res = base - gaussian_filter(base, bg)
    m = np.ones(base.shape, bool) if mask is None else mask
    ys, xs = np.nonzero(m & (res > peak_sig * sigs[0]) & (base == maximum_filter(base, size=box)))
    H = outer[1]
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
    rr = xx ** 2 + yy ** 2
    sector = np.floor((np.arctan2(yy, xx) % (2 * np.pi)) * 4 / np.pi).astype(int) % 8
    out_m = (rr >= outer[0] ** 2) & (rr <= outer[1] ** 2)
    ring_m = (rr >= ring[0] ** 2) & (rr <= ring[1] ** 2)
    rings = [ring_m & (sector == k) for k in range(8)]
    cores = []
    ny, nx = base.shape
    for cy, cx in zip(ys, xs):
        if cy < H or cx < H or cy >= ny - H or cx >= nx - H:
            continue
        ok = True
        for im, sg in zip(imgs, sigs):
            part = im[cy - H:cy + H + 1, cx - H:cx + H + 1]
            b0 = np.median(part[out_m])
            pk = part[H, H] - b0
            if pk < core_sig * sg or pk <= np.median(part[ring_m]) - b0:
                ok = False
                break
            if sum(np.median(part[r]) - b0 > sector_sig * sg for r in rings) < min_sectors:
                ok = False
                break
        if ok:
            cores.append((int(cx), int(cy)))
    return cores, sigs


def crosses_core(path, cores, radius_px, exclude_xy=None, exclude_px=3.0):
    tr = np.asarray(path, float)
    if not len(cores) or tr.ndim != 2 or len(tr) == 0:
        return False
    src = np.asarray(cores, float)
    if exclude_xy is not None:
        src = src[np.hypot(src[:, 0] - exclude_xy[0], src[:, 1] - exclude_xy[1]) > exclude_px]
        if not len(src):
            return False
    if len(tr) == 1:
        return bool(np.hypot(*(src - tr[0]).T).min() <= radius_px)
    a, b = tr[:-1], tr[1:]
    d = b - a
    t = np.clip(((src[:, None, :] - a) * d).sum(-1) / np.maximum((d * d).sum(1), 1e-20), 0, 1)
    dist = np.linalg.norm(src[:, None, :] - (a + t[:, :, None] * d), axis=2)
    return bool(dist.min() <= radius_px)


def rerank(rows, cores, radius_px, path_key="path", exclude_key=None):
    """rows in original rank order; returns a new list: non-crossing first, crossing last, order kept within each."""
    out = []
    for i, r in enumerate(rows):
        ex = r.get(exclude_key) if exclude_key else None
        out.append(dict(r, original_rank=i + 1, crosses_core=crosses_core(r[path_key], cores, radius_px, ex)))
    return sorted(out, key=lambda r: r["crosses_core"])


def path_from_pixels(ys, xs, cx, cy, nbin=None):
    ys, xs = np.asarray(ys, float), np.asarray(xs, float)
    th = np.arctan2(ys - cy, xs - cx)
    # unwrap around the segment's own mean direction so a segment straddling +-pi stays contiguous
    th0 = np.angle(np.exp(1j * th).mean())
    t = np.angle(np.exp(1j * (th - th0)))
    nbin = nbin or max(2, min(12, len(xs) // 4))
    edges = np.linspace(t.min(), t.max() + 1e-9, nbin + 1)
    pts = []
    for k in range(nbin):
        s = (t >= edges[k]) & (t < edges[k + 1])
        if s.any():
            pts.append((float(np.median(xs[s])), float(np.median(ys[s]))))
    return pts
