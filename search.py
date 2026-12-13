"""Score every host galaxy in the given skycells (un-injected search). Run only after PREDECLARATION Part B is
committed. Writes one JSON per cell with every host's status and all arc segments (not only passing ones), so the
selection can be audited and re-thresholded transparently.

Usage: python search.py --data DIR --out DIR --cell C [--cell C ...] | --all-cells
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np

import cards
import cell as C
import select_cuts

HERE = Path(__file__).resolve().parent


def atomic_write(path, text):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def run_cell(data, name, outdir):
    out = Path(outdir) / ("search-%s.json" % name)
    if out.exists():
        return json.loads(out.read_text())["summary"]
    t0 = time.time()
    cl = C.Cell(data, name)
    if cl.catfile is None or "f146" not in cl.img:
        rec = {"summary": {"cell": name, "status": "missing_inputs", "bands": sorted(cl.img)}}
        atomic_write(out, json.dumps(rec))
        return rec["summary"]
    cat = C.load_catalogue(cl.catfile)
    psf = C.measure_psf(cl, cat, {**cl.img, "stack": cl.stack})
    sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / cl.pix for b, v in psf.items()}
    hosts = C.select_hosts(cat)
    rows = []
    for i in hosts:
        x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
        if not (np.isfinite(x) and np.isfinite(y)):
            rows.append({"label": int(cat["label"][i]), "status": "bad_centroid", "arcs": []})
            continue
        r = C.process_host(cl, x, y, sig) or {"status": "none"}
        rows.append({"label": int(cat["label"][i]), "ra": float(cat["ra"][i]), "dec": float(cat["dec"][i]),
                     "x": x, "y": y, "mag_f146": float(cat["kron_abmag"][i]), "status": r.get("status"),
                     "q": r.get("q"), "noise": r.get("noise_mad"), "arcs": r.get("arcs", [])})
    # Review material for every host with an arc passing the adopted version's cuts: a 5-band + stack cutout
    # (float32 npz) and a card PNG. Written before any pixel deletion, so it survives --delete-after.
    cuts_p = HERE / "calibration" / "cuts.json"
    cuts = json.loads((cuts_p if cuts_p.exists() else HERE / "cuts.json").read_text())["cuts"]
    rev = Path(outdir) / "review" / name
    n_flag = 0
    for h in rows:
        h["passes_v1"] = any(select_cuts.passes(a, cuts) for a in h["arcs"])
        if not h["passes_v1"]:
            continue
        n_flag += 1
        rev.mkdir(parents=True, exist_ok=True)
        tag = "%s_%d" % (name, h["label"])
        half = int(round(C.HALF_AS / cl.pix)) + 10
        arrs = {}
        for b, im in list(cl.img.items()) + [("stack", cl.stack)]:
            c, _ = cl.cutout(im, h["x"], h["y"], half)
            if c is not None:
                arrs[b] = c.astype(np.float32)
        np.savez_compressed(rev / (tag + ".npz"), **arrs)
        try:
            cards.make_card(cl, h["x"], h["y"], str(rev / (tag + ".png")))
        except Exception as e:  # a card failure must not fail the cell; the npz cutout is kept
            h["card_error"] = repr(e)[:200]
    ok = [h for h in rows if h["status"] == "ok"]
    summ = {"cell": name, "status": "ok", "bands": sorted(cl.img), "psf": psf, "provenance": cl.prov, "n_hosts": len(rows),
            "n_searchable": len(ok), "n_flag_v1": n_flag, "seconds": round(time.time() - t0, 1)}
    atomic_write(out, json.dumps({"summary": summ, "hosts": rows}, default=float))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", action="append", default=[])
    ap.add_argument("--all-cells", action="store_true")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    cells = a.cell
    if a.all_cells:
        inv = json.loads((HERE / "inventory" / "1061-skycell-products.json").read_text())
        cells = sorted({re.search(r"_(054m53x\d\dy\d\d)_", p["filename"]).group(1) for p in inv})
    for c in cells:
        print(json.dumps(run_cell(a.data, c, a.out)), flush=True)


if __name__ == "__main__":
    main()
