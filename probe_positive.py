"""Run the pipeline at named known-lens positions (positive controls, never used to set thresholds) and on
ECLIPSE grade-X positions (known non-lenses). Prints every arc with all features.
Usage: python probe_positive.py --data DIR --cell CELL --targets targets.json"""
import argparse
import json

import numpy as np

import cell as C
import criteria


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--T", type=float, default=0.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    cl = C.Cell(a.data, a.cell)
    cat = C.load_catalogue(cl.catfile)
    psf = C.measure_psf(cl, cat, {**cl.img, "stack": cl.stack})
    print("PSF", json.dumps(psf))
    sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / cl.pix for b, v in psf.items()}
    res = {}
    for t in json.load(open(a.targets)):
        x, y = cl.sky_to_pix(t["ra"], t["dec"])
        if not (0 < x < cl.shape[1] and 0 < y < cl.shape[0]):
            continue
        # snap to the nearest catalogued extended source within 0.5" (host centre)
        d = np.hypot(cat["x_centroid"] - x, cat["y_centroid"] - y)
        j = int(np.argmin(d))
        if d[j] * cl.pix < 0.5:
            x, y = cat["x_centroid"][j], cat["y_centroid"][j]
        r = C.process_host(cl, float(x), float(y), sig)
        arcs = (r or {}).get("arcs", [])
        res[t["id"]] = {"x": float(x), "y": float(y), "status": (r or {}).get("status"),
                        "arcs": sorted(arcs, key=lambda s: -s["sn_int"])[:5],
                        "passes_T": [criteria.passes(s, a.T) for s in sorted(arcs, key=lambda s: -s["sn_int"])[:5]]}
        print(t["id"], res[t["id"]]["status"])
        for s, p in zip(res[t["id"]]["arcs"], res[t["id"]]["passes_T"]):
            print("   sn=%.1f r=%.2f az=%.0f lw=%.1f mis=%.0f bands=%s pass=%s" % (
                s["sn_int"], s["radius"], s["az_extent_deg"], s["length_width"], s["misalign_deg"],
                {k[3:]: round(v, 1) for k, v in s.items() if k.startswith("sn_f") and v is not None}, p))
    if a.out:
        json.dump({"psf": psf, "results": res}, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
