"""Stamp images for the report's top-20 targets (instructed by Ops, 13 Dec 2026). Visualisation only.

For each empirical and fallback top-20 row it reads the stored five-band cutout (.npz, 167 x 167 pixels at 0.055",
about 9.2" across) that the scoring used. It writes two PNG panels:
  - colour: F158 (red), F106 (green), F062 (blue), arcsinh stretch, common across bands;
  - residual: the detection stack minus v1's own harmonic host model (lenscore.host_model, unchanged), linear grey
    scale clipped at +-5 robust sigma.
Nothing is scored, fitted for a statistic or re-ranked. A 1" scale bar sits bottom left. Panels are shown north up,
east left: the L3 skycell grid has +y to the north and +x to the west, so the array is flipped vertically for display
(north_up). check_orientation.py measures each stamp's directions from its own skycell WCS (all 40 within 1.4 degrees;
img/ORIENT.md). Display only. The model is centred on the
flux-weighted light peak within 6 pixels of the stamp centre, so the residual is indicative.

usage: python -I make_stamps.py EXPERIMENT_DIR OUT_DIR [CAND_ID=NPZ_PATH ...]
The npz path recorded in each scoring record is used unless an override is given. A manifest with each npz sha256 is
written to OUT_DIR/STAMPS.json.
"""
import hashlib, json, struct, sys, zlib
from pathlib import Path

import numpy as np

PIX = 0.055
SCALE = 2          # nearest-neighbour upscale for print


def png(path, rgb):
    """Write an 8-bit RGB PNG with no dependencies beyond zlib."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def bar(img, colour):
    n = int(round(1.0 / PIX))
    y0 = img.shape[0] - 8
    img[y0:y0 + 2, 6:6 + n] = colour
    return img


def north_up(a):
    """Rows reversed so that array +y (north) is at the top of the image and +x (west) stays on the right."""
    return np.ascontiguousarray(a[::-1])


def colour_panel(z):
    bands = [np.nan_to_num(z[b].astype(np.float64)) for b in ("f158", "f106", "f062")]
    sky = [np.median(b) for b in bands]
    bands = [b - s for b, s in zip(bands, sky)]
    noise = np.median([1.4826 * np.median(np.abs(b - np.median(b))) for b in bands]) + 1e-12
    soft = 3.0 * noise
    peak = np.percentile(np.max(bands, axis=0), 99.7)
    out = [np.arcsinh(np.clip(b, 0, None) / soft) / np.arcsinh(peak / soft) for b in bands]
    rgb = (np.clip(np.stack(out, -1), 0, 1) * 255).astype(np.uint8)
    return bar(north_up(rgb), 255)


def residual_panel(z, lc):
    st = np.nan_to_num(z["stack"].astype(np.float64))
    valid = np.isfinite(z["stack"])
    c = (st.shape[1] - 1) / 2
    # centre the smooth model on the host's light peak near the stamp centre (flux-weighted, 3 px radius), so that a
    # sub-pixel offset does not leave a dipole; for display only
    y, x = np.mgrid[0:st.shape[0], 0:st.shape[1]]
    near = np.hypot(x - c, y - c) <= 6
    iy, ix = np.unravel_index(np.argmax(np.where(near, st, -np.inf)), st.shape)
    w = np.where(np.hypot(x - ix, y - iy) <= 3, np.clip(st, 0, None), 0.0)
    cx, cy = (float((w * x).sum() / w.sum()), float((w * y).sum() / w.sum())) if w.sum() > 0 else (c, c)
    _, res, _ = lc.host_model(st, valid, cx, cy, 4.0 / PIX)
    s = 1.4826 * np.median(np.abs(res[valid] - np.median(res[valid]))) + 1e-12
    g = ((np.clip(res / (5 * s), -1, 1) + 1) / 2 * 255).astype(np.uint8)
    rgb = np.repeat(g[..., None], 3, -1)
    return bar(north_up(rgb), 255)


def up(a):
    return np.repeat(np.repeat(a, SCALE, 0), SCALE, 1)


def main(root, out, overrides):
    root, out = Path(root), Path(out)
    sys.path.insert(0, str(root))
    import lenscore as lc
    out.mkdir(parents=True, exist_ok=True)
    mv = json.loads((root / "v2/results/ranked_v22_r2_supplement_20261213_merged_view.json").read_bytes())
    rec = {}
    for f in ("ranked_v22_r2_merged.jsonl", "ranked_v22_r2_supplement_20261213.jsonl"):
        for line in (root / "v2/results" / f).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                rec[d["cand_id"]] = d
    man = []
    for cls in ("empirical", "fallback"):
        for r in mv["classes"][cls]["rows"][:20]:
            cid = r["cand_id"]
            p = Path(overrides.get(cid, rec[cid]["npz"]))
            z = np.load(p, allow_pickle=False)
            stem = "%s_%02d_%s" % (cls[:3], r["merged_rank"], cid)
            png(out / (stem + "_colour.png"), up(colour_panel(z)))
            png(out / (stem + "_residual.png"), up(residual_panel(z, lc)))
            man.append(dict(cls=cls, rank=r["merged_rank"], cand_id=cid, npz=str(p),
                            npz_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), stem=stem))
    (out / "STAMPS.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("wrote", len(man), "stamp pairs")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]))
