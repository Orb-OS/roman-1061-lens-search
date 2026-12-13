"""Acceptance test (1): does host selection keep the real ECLIPSE deflectors?

For every ECLIPSE object in inventory/eclipse-in-footprint.json:
  * the skycells whose footprint (s_region polygon in inventory/1061-rows.json) contains it (cells overlap, so a
    lens can sit in two or more), whether each cell has been scored (Windows laptop search_v1 cells and the Apple M2 Max Mac batch-1
    cells_scored list in review_records/mac_batch1/lens-status.json), and whether its F146 catalogue is local;
  * for each local catalogue, the nearest catalogue row (any distance) and every row within 2.5", with v1's host cuts
    (cell.select_hosts: is_extended and 15 <= F146 kron AB <= 22, finite; plus v1's 4" edge test) and the v2 host
    cuts (select_hosts_v2), and which cut drops the row.

  python eclipse_hosts.py --data DIR [DIR ...] --search-v1 DIR --out FILE.json
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R_MATCH = 2.5            # arcsec
V1_MAG = (15.0, 22.0)
V1_HALF_PX = int(round(4.0 / 0.0549835))
V2_HALF_PX = 109         # v2core.HALF (12" cutout) plus nothing: v2 needs the whole 12" box inside the cell
NPIX = 5000

# v2 host selection (PREDECLARATION_v2.md amendment D4, 11 Dec 2026): is_extended, finite F146 kron AB <= 23,
# no bright limit (v1's F146 >= 15 bound dropped the grade-A lens L013749, kron_abmag 14.60).
V2_FAINT = 23.0


def select_hosts_v2(cat):
    """v2 host list: is_extended and finite F146 kron AB <= V2_FAINT. No bright limit. Returns catalogue indices."""
    m = cat["kron_abmag"]
    ext = cat["is_extended"].astype(bool)
    return np.where(ext & np.isfinite(m) & (m <= V2_FAINT))[0]


def added_hosts_v2(cat):
    """Hosts v2 selects that v1 never did because of v1's bright limit: is_extended and F146 < 15 (finite)."""
    m = cat["kron_abmag"]
    ext = cat["is_extended"].astype(bool)
    return np.where(ext & np.isfinite(m) & (m < V1_MAG[0]))[0]


def v2_reasons(row):
    r = []
    if not row["is_extended"]:
        r.append("is_extended False")
    m = row["kron_abmag"]
    if not np.isfinite(m):
        r.append("non-finite F146 mag")
    elif m > V2_FAINT:
        r.append("F146 %.2f > %.0f" % (m, V2_FAINT))
    return r


def v1_reasons(row):
    r = []
    if not row["is_extended"]:
        r.append("is_extended False")
    m = row["kron_abmag"]
    if not np.isfinite(m):
        r.append("non-finite F146 mag")
    elif m < V1_MAG[0]:
        r.append("F146 %.2f < 15" % m)
    elif m > V1_MAG[1]:
        r.append("F146 %.2f > 22" % m)
    x, y = row["x_centroid"], row["y_centroid"]
    if not (np.isfinite(x) and np.isfinite(y)):
        r.append("non-finite centroid")
    else:
        xi, yi = int(round(x)), int(round(y))
        if xi - V1_HALF_PX < 0 or yi - V1_HALF_PX < 0 or xi + V1_HALF_PX + 1 > NPIX or yi + V1_HALF_PX + 1 > NPIX:
            r.append("v1 edge (4\" cutout leaves the cell)")
    return r


def v2_edge(row):
    x, y = row["x_centroid"], row["y_centroid"]
    xi, yi = int(round(x)), int(round(y))
    return xi - V2_HALF_PX < 0 or yi - V2_HALF_PX < 0 or xi + V2_HALF_PX + 1 > NPIX or yi + V2_HALF_PX + 1 > NPIX


def tangent(ra, dec, ra0, dec0):
    x = (ra - ra0) * np.cos(np.radians(dec0)) * 3600.0
    y = (dec - dec0) * 3600.0
    return x, y


def cell_polygons():
    """cell -> polygon (ra, dec) from the s_region of any F146 row of inventory/1061-rows.json."""
    rows = json.loads((ROOT / "inventory" / "1061-rows.json").read_text())
    out = {}
    for r in rows:
        m = re.search(r"_(054m53x\d+y\d+)_", r.get("fileSetName", "") + "_")
        s = r.get("s_region") or ""
        if not m or m.group(1) in out or not s.startswith("POLYGON"):
            continue
        v = [float(t) for t in s.split()[2:]]
        out[m.group(1)] = np.array(v).reshape(-1, 2)
    return out


def inside(poly, ra, dec):
    x, y = tangent(poly[:, 0], poly[:, 1], ra, dec)
    n, c = len(x), False
    j = n - 1
    for i in range(n):
        if ((y[i] > 0) != (y[j] > 0)) and (0 < (x[j] - x[i]) * (0 - y[i]) / (y[j] - y[i]) + x[i]):
            c = not c
        j = i
    return c


def scored_cells(search_v1):
    laptop = set()
    if search_v1:
        for f in glob.glob(str(Path(search_v1) / "search-*.json")):
            laptop.add(re.search(r"search-(054m53x\d+y\d+)", f).group(1))
    p = ROOT / "review_records" / "mac_batch1" / "lens-status.json"
    mac = set(json.loads(p.read_text()).get("cells_scored", [])) if p.exists() else set()
    return laptop, mac


COLS = ["label", "ra", "dec", "x_centroid", "y_centroid", "kron_abmag", "kron_abmag_err", "is_extended", "segment_area",
        "fluxfrac_radius_50", "kron_radius", "ellipticity", "nn_distance", "warning_flags", "image_flags",
        "image_flags2", "det_significance"]


def rowdict(cat, i, d):
    row = {k: (cat[k][i].item() if hasattr(cat[k][i], "item") else cat[k][i]) for k in COLS}
    row["is_extended"] = bool(row["is_extended"])
    row["dist_as"] = float(d)
    row["v1_dropped_by"] = v1_reasons(row)
    row["v1_selected"] = not row["v1_dropped_by"]
    row["v2_dropped_by"] = v2_reasons(row)
    row["v2_selected"] = not row["v2_dropped_by"]
    row["v2_edge"] = bool(v2_edge(row))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+")
    ap.add_argument("--search-v1")
    ap.add_argument("--out")
    a = ap.parse_args()
    ecl = json.loads((ROOT / "inventory" / "eclipse-in-footprint.json").read_text())
    polys = cell_polygons()
    laptop, mac = scored_cells(a.search_v1)
    cats = {}
    for d in a.data:
        for f in sorted(glob.glob(str(Path(d) / "*_f146_cat.parquet"))):
            c = re.search(r"_(054m53x\d+y\d+)_", f).group(1)
            cats.setdefault(c, f)
    loaded = {}
    out = {"cells_with_catalogue": sorted(cats), "data_dirs": a.data, "v2_faint": V2_FAINT, "lenses": []}
    for e in ecl:
        ra, dec = float(e["RA_obj"]), float(e["DEC_obj"])
        rec = {"id": e["Unique_Identifier"], "grade": e["Expert_Grade"], "ra": ra, "dec": dec, "cells": []}
        for cell in sorted(c for c, p in polys.items() if inside(p, ra, dec)):
            ce = {"cell": cell, "scored_v1": "Windows laptop" if cell in laptop else ("Apple M2 Max Mac batch 1" if cell in mac else "not scored"),
                  "catalogue_local": cell in cats}
            if cell in cats:
                if cell not in loaded:
                    t = pq.read_table(cats[cell], columns=COLS)
                    loaded[cell] = {k: np.asarray(t.column(k)) for k in COLS}
                cat = loaded[cell]
                X, Y = tangent(cat["ra"], cat["dec"], ra, dec)
                dist = np.hypot(X, Y)
                order = np.argsort(dist)
                ce["nearest"] = rowdict(cat, order[0], dist[order[0]])
                ce["within_2.5as"] = [rowdict(cat, i, dist[i]) for i in order[:20] if dist[i] <= R_MATCH]
                ce["v1_host_within_2.5as"] = any(r["v1_selected"] for r in ce["within_2.5as"])
                ce["v2_host_within_2.5as"] = any(r["v2_selected"] for r in ce["within_2.5as"])
            rec["cells"].append(ce)
        out["lenses"].append(rec)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print("| lens | grade | cell | scored (v1) | nearest row | dist | F146 | ext | v1 | v2 | v2 edge |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out["lenses"]:
        if not r["cells"]:
            print("| %s | %s | none in inventory | | | | | | | | |" % (r["id"], r["grade"]))
        for c in r["cells"]:
            n = c.get("nearest")
            if n is None:
                print("| %s | %s | %s | %s | catalogue not local | | | | | | |" % (r["id"], r["grade"], c["cell"], c["scored_v1"]))
                continue
            print("| %s | %s | %s | %s | label %d | %.2f\" | %.2f | %s | %s | %s | %s |" % (
                r["id"], r["grade"], c["cell"], c["scored_v1"], n["label"], n["dist_as"], n["kron_abmag"], n["is_extended"],
                "kept" if n["v1_selected"] else "; ".join(n["v1_dropped_by"]),
                "kept" if n["v2_selected"] else "; ".join(n["v2_dropped_by"]), "yes" if n["v2_edge"] else "no"))
    tot1 = tot2 = 0
    for cell, f in cats.items():
        t = pq.read_table(f, columns=["kron_abmag", "is_extended"])
        cat = {k: np.asarray(t.column(k)) for k in ("kron_abmag", "is_extended")}
        m, ext = cat["kron_abmag"], cat["is_extended"].astype(bool)
        tot1 += int((ext & np.isfinite(m) & (m >= V1_MAG[0]) & (m <= V1_MAG[1])).sum())
        tot2 += len(select_hosts_v2(cat))
    print("\nhosts over %d local catalogues: v1 %d -> v2 %d (x%.2f)" % (len(cats), tot1, tot2, tot2 / max(tot1, 1)))


if __name__ == "__main__":
    main()
