"""Annotated colour and residual stamps for the report's top-20 targets (instructed by Ops, 13 Dec 2026). Display only.

Every mark is drawn from stored records. Nothing is scored, fitted or re-ranked:
  - the v1 search record of the host (search-<cell>.json, written when the cell was searched): the residual arc
    segment that set the host's v1 statistic (the segment whose integrated S/N equals the stored v1_max_sn_int),
    drawn as an arc at its flux-weighted radius over its measured azimuthal extent about the catalogue centre (the
    search records keep the segment's measurements, not its pixel outline, so the trace is constructed, not traced);
  - the catalogue centre of the host (white cross);
  - a compass drawn from the stamp's own WCS directions (img/ORIENT.json from check_orientation.py). The panels from
    make_stamps are flipped to north up, so every
    mark position and the segment angle are mirrored into that display frame before drawing (to_display).
  - the v2.2 lens fit (the scoring record): a circle of radius theta_E (the value in the tables: the five-fit median
    when gated) about the fitted lens centre of the single-start fit.
The background is the same residual as the plain residual panel (make_stamps.residual_panel).
The v2.2 records keep the counter-image result but not its position, so no counter-image position is drawn.

usage: python -I make_annotated.py EXPERIMENT_DIR IMG_DIR [CELL=SEARCH_JSON ...]
Reads IMG_DIR/STAMPS.json (from make_stamps.py) for the cutout paths. Writes IMG_DIR/<stem>_annot.png and
IMG_DIR/ANNOT.json (marks, one-line caption, and the sha256 of every record file read).
"""
import hashlib, json, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_stamps as MS  # noqa: E402

PIX = 0.0549835          # cell.PIX, arcsec per pixel
UP = 3                   # upscale for drawing
HALF = 83                # review cutout half-size in pixels (batch_cutouts: round(4.0 / PIX) + 10)
# Mark style follows the early exploratory figures (white cross on the host, a dashed amber radial line from the host
# through the feature, a cyan trace along it with a small circle on it), drawn here from our own stored records.
RADIAL = (243, 186, 112)  # dashed radial line, host -> segment midpoint and beyond: amber #f3ba70
ARC = (110, 242, 223)     # v1 flagged segment, traced along its radius and extent: cyan #6ef2df
THETA = (255, 255, 255)   # theta_E circle about the fitted lens centre: dotted white
CROSS = (255, 255, 255)   # catalogue centre: white
SPOT = 0.30               # arcsec, circle on the segment midpoint


def put(img, x, y, c, w=1):
    h, wd, _ = img.shape
    for dy in range(-w, w + 1):
        for dx in range(-w, w + 1):
            xi, yi = int(round(x)) + dx, int(round(y)) + dy
            if 0 <= xi < wd and 0 <= yi < h:
                img[yi, xi] = c


def poly(img, pts, c, w=1):
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for t in np.linspace(0, 1, n + 1):
            put(img, x0 + t * (x1 - x0), y0 + t * (y1 - y0), c, w)


def dashed(img, p0, p1, c, w=1, on=7, off=5):
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0)
    s = 0.0
    while s < L:
        e = min(L, s + on)
        poly(img, [(x0 + (x1 - x0) * s / L, y0 + (y1 - y0) * s / L), (x0 + (x1 - x0) * e / L, y0 + (y1 - y0) * e / L)], c, w)
        s += on + off


def dotted_circle(img, cx, cy, r, c):
    n = max(24, int(2 * math.pi * r / 6))
    for th in np.linspace(0, 2 * math.pi, n, endpoint=False):
        put(img, cx + r * math.cos(th), cy + r * math.sin(th), c, 1)


def draw_marks(img, cx, cy, a, lx, ly, te):
    k = UP / PIX                                     # display pixels per arcsec
    if te and te > 0:
        dotted_circle(img, lx, ly, te * k, THETA)
    if a is not None:
        r, th = a["radius"] * k, a["theta0"]
        ux, uy = math.cos(th), math.sin(th)
        dashed(img, (cx + 0.15 * k * ux, cy + 0.15 * k * uy), (cx + (a["radius"] + 0.9) * k * ux, cy + (a["radius"] + 0.9) * k * uy), RADIAL, 1)
        poly(img, arc_pts(cx, cy, r, th, math.radians(a["az_extent_deg"])), ARC, 2)
        poly(img, arc_pts(cx + r * ux, cy + r * uy, SPOT * k, 0.0, 2 * math.pi, 90), ARC, 1)
    for d in list(range(-9, -2)) + list(range(3, 10)):
        put(img, cx + d, cy, CROSS, 1)
        put(img, cx, cy + d, CROSS, 1)


CROP = 3.0                # arcsec half-width of the displayed window (6 arcsec square, centred on the stamp)


def crop(img, orient):
    """The central CROP-arcsec window of a marked panel, with a fresh 1-arcsec bar (bottom left)."""
    c, h = (HALF + 0.5) * UP, int(round(CROP / PIX * UP))
    out = img[int(c) - h:int(c) + h, int(c) - h:int(c) + h].copy()
    n, y0 = int(round(UP / PIX)), out.shape[0] - 14
    out[y0:y0 + 4, 10:10 + n] = 255
    compass(out, orient["north_deg"], orient["east_deg"])
    return out


# 5 x 7 glyphs for the compass letters
GLYPH = {"N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
         "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"]}


def glyph(img, ch, x0, y0, s=2):
    for j, row in enumerate(GLYPH[ch]):
        for i, b in enumerate(row):
            if b == "1":
                img[y0 + j * s:y0 + (j + 1) * s, x0 + i * s:x0 + (i + 1) * s] = 255


def compass(img, north_deg, east_deg):
    """Sky orientation, top right, drawn from the stamp's own measured WCS directions (img/ORIENT.json, written by
    check_orientation.py): north_deg is north's direction clockwise from up, east_deg is east's anticlockwise from left,
    in the north-up display frame (make_stamps.north_up)."""
    h, w = img.shape[:2]
    ox, oy, L = w - 16, 58, 30                            # arrows start at the corner of the L
    n = math.radians(north_deg)
    e = math.radians(east_deg)
    tips = {"N": (ox + L * math.sin(n), oy - L * math.cos(n)), "E": (ox - L * math.cos(e), oy + L * math.sin(e))}
    for ch, (tx, ty) in tips.items():
        poly(img, [(ox, oy), (tx, ty)], (255, 255, 255), 1)
        ang = math.atan2(ty - oy, tx - ox)
        for s in (-1, 1):                                 # arrowhead
            hx, hy = tx - 7 * math.cos(ang + s * 0.45), ty - 7 * math.sin(ang + s * 0.45)
            poly(img, [(tx, ty), (hx, hy)], (255, 255, 255), 1)
        gx = tx + (4 if ch == "N" else -14) - (5 if ch == "N" else 0)
        gy = ty - (18 if ch == "N" else 7)
        glyph(img, ch, int(round(gx)), int(round(gy)))


def arc_pts(cx, cy, r, th0, ext, n=120):
    th = np.linspace(th0 - ext / 2, th0 + ext / 2, n)
    return list(zip(cx + r * np.cos(th), cy + r * np.sin(th)))


def clock(th):
    """Image-frame direction of an angle measured from +x towards +y (rows run downwards), as a clock position."""
    deg = math.degrees(math.atan2(-math.sin(th), math.cos(th)))       # anticlockwise from the right, image up
    h = int(round((90 - deg) / 30.0)) % 12
    return 12 if h == 0 else h


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def find_search(npz, origin, cell, overrides):
    if cell in overrides:
        return Path(overrides[cell])
    for root in (Path(npz).parent.parent.parent, Path(origin) if origin else None):
        if root is not None and (root / ("search-%s.json" % cell)).exists():
            return root / ("search-%s.json" % cell)
    raise FileNotFoundError("no search record for %s" % cell)


def main(root, imgdir, overrides):
    root, imgdir = Path(root), Path(imgdir)
    sys.path.insert(0, str(root))
    import lenscore as lc
    man = json.loads((imgdir / "STAMPS.json").read_bytes())
    orient = {o["cand_id"]: o for o in json.loads((imgdir / "ORIENT.json").read_bytes())}   # check_orientation.py
    mv = json.loads((root / "v2/results/ranked_v22_r2_supplement_20261213_merged_view.json").read_bytes())
    rows = {r["cand_id"]: r for c in ("empirical", "fallback") for r in mv["classes"][c]["rows"][:20]}
    rec = {}
    for f in ("ranked_v22_r2_merged.jsonl", "ranked_v22_r2_supplement_20261213.jsonl"):
        for line in (root / "v2/results" / f).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                rec[d["cand_id"]] = d
    out = []
    for m in man:
        cid = m["cand_id"]
        cell, label = cid.rsplit("_", 1)
        r, row = rec[cid], rows[cid]
        try:
            sp = find_search(m["npz"], row.get("origin") or r.get("origin"), cell, overrides)
        except FileNotFoundError:
            sp = None                                  # recorded in the caption; nothing is drawn for v1
        a, h = None, {"x": r["x"], "y": r["y"]}
        if sp is not None:
            hosts = json.loads(sp.read_bytes())["hosts"]
            h = next(x for x in hosts if int(x["label"]) == int(label))
            arcs = h.get("arcs") or []
            a = min(arcs, key=lambda s: abs(s["sn_int"] - row["v1_max_sn_int"])) if arcs else None
            if a is None or abs(a["sn_int"] - row["v1_max_sn_int"]) > 1e-6 * max(1.0, row["v1_max_sn_int"]):
                raise SystemExit("%s: no stored v1 segment matches v1_max_sn_int" % cid)
        z = np.load(m["npz"], allow_pickle=False)
        img = np.repeat(np.repeat(MS.residual_panel(z, lc), UP, 0), UP, 1)
        col = np.repeat(np.repeat(MS.colour_panel(z), UP, 0), UP, 1)
        # catalogue centre inside the review cutout, in display pixels
        fx, fy = float(h["x"]) - round(float(h["x"])), float(h["y"]) - round(float(h["y"]))
        cx, cy = (HALF + fx + 0.5) * UP - 0.5, (HALF + fy + 0.5) * UP - 0.5
        H = (2 * HALF + 1) * UP                         # display rows; panels are flipped north up (to_display)
        s1 = (r.get("cascade") or {}).get("stage1") or {}
        lp = s1.get("lens_params") or {}
        lx, ly = cx + lp.get("lx", 0.0) / PIX * UP, cy + lp.get("ly", 0.0) / PIX * UP
        # to_display: mirror rows (y -> H - 1 - y) and the segment angle (theta -> -theta) into the north-up frame
        cy, ly = H - 1 - cy, H - 1 - ly
        ad = dict(a, theta0=-a["theta0"]) if a is not None else None
        te = row["theta_e"]
        # the same marks on both panels
        for panel, suffix in ((img, "_annot.png"), (col, "_acol.png")):
            draw_marks(panel, cx, cy, ad, lx, ly, te)
            MS.png(imgdir / (m["stem"] + suffix), crop(panel, orient[cid]))
        cnt = row.get("counter") or (s1.get("checks") or {}).get("counter", {}).get("result")
        if a is not None:
            ext = a["az_extent_deg"]
            where = "centred at %d o'clock" % clock(ad["theta0"])     # display frame, north up
            cap = ("v1 residual arc S/N %.0f at r = %.2f″, spanning %.0f°, %s; v2.2 θE %.2f″"
                   % (a["sn_int"], a["radius"], ext, where, te))
        else:
            cap = "v1 search record for this skycell is not on disk, so no segment is drawn; v2.2 θE %.2f″" % te
        out.append(dict(cls=m["cls"], rank=m["rank"], cand_id=cid, stem=m["stem"], caption=cap,
                        v1_segment=({k: a[k] for k in ("sn_int", "radius", "az_extent_deg", "theta0", "rad_width")}
                                    if a is not None else None),
                        theta_e=te, lens_centre_as=[lp.get("lx"), lp.get("ly")], counter=cnt,
                        search_record=str(sp) if sp else None, search_sha256=sha(sp) if sp else None))
    (imgdir / "ANNOT.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", len(out), "annotated stamps")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]))
