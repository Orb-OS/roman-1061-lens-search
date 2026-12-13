"""Score single review NPZ cutouts with v1 (cell.process_host + adopted cuts) and v2 (v2core.process).

NPZ mode is UNTESTED: the cutout is 9.2" (v1's 4" box fits; v2's 12" box is NaN-padded), per-pixel err is a constant
from the cutout's own sky scatter, and the PSF/noise come from the cell context cache if present, else Gaussian
defaults (rescore.FWHM_DEFAULT / NOISE_DEFAULT). Every result is marked UNVERIFIED.

  python score_npz.py --npz FILE.npz [FILE.npz ...] --cache DIR --out FILE.jsonl --catalogues DIR [DIR ...]

The NPZ is centred on round(x), round(y) of the catalogue centroid; the sub-pixel centre is restored from the cell's
F146 catalogue (label from the file name <cell>_<label>.npz) found in --catalogues. v2 is sensitive to a 0.3 px
centre change (control L003345: dBIC +1277 with it, -5896 without).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

import v2core as V
import rescore as R

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cell as C            # noqa: E402
import select_cuts          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--catalogues", nargs="*", default=[])
    ap.add_argument("--T", type=float, default=1000.0)
    ap.add_argument("--Tc", type=float, default=500.0)
    a = ap.parse_args()
    cuts = json.loads((ROOT / "calibration" / "cuts.json").read_text())["cuts"]
    fh = open(a.out, "a")
    for p in a.npz:
        key = Path(p).stem
        cell = key.split("_")[0]
        ctx = R.NpzContext(p, cell, a.cache)
        cl = ctx.cell
        fw = {b: (ctx.psf_info.get(b, {}).get("fwhm_as") or R.FWHM_DEFAULT.get(b, 0.25)) for b in list(V.BANDS) + ["stack"]}
        sig = {b: f / 2.355 / V.PIX for b, f in fw.items()}
        fx = fy = 0.0
        label = int(key.split("_")[1])
        cats = [f for d in a.catalogues for f in glob.glob(str(Path(d) / ("*_%s_f146_cat.parquet" % cell)))]
        if cats:
            cat = C.load_catalogue(cats[0])
            j = np.where(cat["label"] == label)[0]
            if len(j):
                x, y = float(cat["x_centroid"][j[0]]), float(cat["y_centroid"][j[0]])
                fx, fy = x - round(x), y - round(y)
        cx, cy = cl.x + fx, cl.y + fy
        r1 = C.process_host(cl, cx, cy, sig) or {"status": "none"}
        arcs = r1.get("arcs", [])
        p1 = any(select_cuts.passes(arc, cuts) for arc in arcs)
        r2 = V.process(ctx, cx, cy)
        d2 = {"detected": V.decide(r2, a.T)["detected"], "confirmed": V.decide(r2, a.Tc)["confirmed"]}
        rec = {"key": key, "cell": cell, "npz": str(p), "source": ctx.source, "verified": False,
               "subpixel_offset": [fx, fy], "catalogue_found": bool(cats),
               "v1": {"status": r1.get("status"), "passes_v1": p1, "n_arcs_geom": len(arcs),
                      "arcs": [{k: arc.get(k) for k in ("radius", "sn_int", "az_extent", "tang_len", "rad_width", "n_bands")}
                               for arc in arcs]},
               "v2_decision": d2, "res": r2}
        fh.write(json.dumps(rec, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)) + "\n")
        fh.flush()
        ch = r2.get("checks", {})
        print(key, "| v1:", r1.get("status"), "passes_v1", p1, "arcs", len(arcs),
              "| v2:", r2.get("status"), "dBIC %.1f" % (r2.get("score") or 0), "thetaE", r2.get("theta_e"),
              "sigma", r2.get("theta_e_sigma"), d2,
              {k: (ch.get(k) or {}).get("result") if isinstance(ch.get(k), dict) else ch.get(k)
               for k in ("multiply_imaged", "counter", "colour", "tangential", "curvature")},
              "| UNVERIFIED (NPZ mode)", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
