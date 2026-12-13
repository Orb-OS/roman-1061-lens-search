"""Ranged-read cutouts (data + err, five bands, detection stack) around the ECLIPSE lenses whose cells are not local,
through batch_cutouts.run_single (rangecut.py's network policy: pinned inventory, exact hosts, >= 4 s pacing, cap).

Each lens uses the cell (from inventory/1061-skycell-products.json) where its host sits furthest from an edge; the
cutout half-size is the largest of 219 px (24") that fits, and at least v2core.HALF + 10 = 119 px.
Edge and gap cases (no catalogue row within 1", or no 12" box in any cell) are recorded and not fetched.

  python fetch_eclipse_v3.py --out DIR --catalogues DIR [DIR ...] [--cap 400]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import batch_cutouts as BC   # noqa: E402
import rangecut as rc        # noqa: E402

# lens -> candidate cells (from eclipse_hosts.py's polygon test, v2work/eclipse_hosts.json)
TARGETS = {"EUCL-DR1-L011570": ["054m53x65y62"], "EUCL-DR1-L011565": ["054m53x59y62"],
           "EUCL-DR1-L016185": ["054m53x59y67", "054m53x59y66"], "EUCL-DR1-L013749": ["054m53x61y64"],
           "EUCL-DR1-L009995": ["054m53x62y55", "054m53x61y55"], "EUCL-DR1-L004229": ["054m53x64y55"],
           "EUCL-DR1-L007887": ["054m53x63y65"]}
MAX_HALF, MIN_HALF, NPIX = 219, 119, 5000


def product_names(cell):
    r = json.loads((ROOT / "inventory" / "1061-skycell-products.json").read_text())
    out = {}
    for b in BC.BANDS:
        hits = sorted(x["filename"] for x in r if x["filename"].endswith("_%s_%s_coadd.asdf" % (cell, b)))
        if hits:
            out[b] = hits[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--catalogues", nargs="+", required=True)
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rc.set_request_cap(a.cap)
    ecl = {e["Unique_Identifier"]: e for e in json.loads((ROOT / "inventory" / "eclipse-in-footprint.json").read_text())}
    plan = []
    for uid, cells in TARGETS.items():
        if a.only and uid not in a.only:
            continue
        ra, dec = float(ecl[uid]["RA_obj"]), float(ecl[uid]["DEC_obj"])
        best = None
        for cell in cells:
            f = [p for d in a.catalogues for p in glob.glob(str(Path(d) / ("*_%s_f146_cat.parquet" % cell)))]
            if not f:
                continue
            t = pq.read_table(f[0], columns=["label", "ra", "dec", "x_centroid", "y_centroid"]).to_pydict()
            d = np.hypot((np.array(t["ra"]) - ra) * np.cos(np.radians(dec)), np.array(t["dec"]) - dec) * 3600
            i = int(np.argmin(d))
            x, y = t["x_centroid"][i], t["y_centroid"][i]
            margin = int(min(round(x), round(y), NPIX - 1 - round(x), NPIX - 1 - round(y)))
            row = {"uid": uid, "cell": cell, "label": int(t["label"][i]), "dist_as": float(d[i]), "x": x, "y": y,
                   "margin_px": margin, "cat": f[0]}
            if best is None or (row["dist_as"] <= 1.0, margin) > (best["dist_as"] <= 1.0, best["margin_px"]):
                best = row
        if best is None or best["dist_as"] > 1.0:
            best = dict(best or {"uid": uid}, status="gap: no F146 catalogue row within 1\"")
        elif best["margin_px"] < MIN_HALF:
            best["status"] = "edge: no 12\" box (+10 px) inside any cell (margin %d px)" % best["margin_px"]
        else:
            best["half"] = min(MAX_HALF, best["margin_px"])
            best["status"] = "fetch"
        plan.append(best)
        print(json.dumps({k: v for k, v in best.items() if k != "cat"}), flush=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    for p in plan:
        if p["status"] != "fetch":
            continue
        npz = out / ("%s_%s_%d_e%d.npz" % (p["uid"][-7:], p["cell"], p["label"], 2 * p["half"] + 1))
        if npz.exists():
            continue
        rec = {"summary": {"cell": p["cell"], "provenance": {b: {"file": n} for b, n in product_names(p["cell"]).items()}}}
        BC.run_single(out, p["cell"], rec, p["label"], p["cat"], 0, out / "rangecut-ledger.jsonl",
                      err_half=p["half"], err_path=npz, skip_review=True)
    print(json.dumps({"status": "complete", "requests": rc.requests_used()}), flush=True)


if __name__ == "__main__":
    main()
