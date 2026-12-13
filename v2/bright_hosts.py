"""List the bright hosts (is_extended, finite F146 kron AB < 15) that v1 never selected, for every scored cell.

Scored cells: Windows laptop search_v1 (search-*.json in --search dirs), Apple M2 Max Mac batches (cells_scored in
review_records/mac_batch*/lens-status.json) and any further --search dirs (e.g. refused-cell catch-up runs).
Catalogues are read from the --data directories (first found wins). Cells whose catalogue is not local are listed
under "missing_catalogue"; this script fetches nothing.

  python bright_hosts.py --data DIR [DIR ...] --search DIR [DIR ...] --out bright_hosts.json
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import eclipse_hosts as EH

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+")
    ap.add_argument("--search", nargs="*", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()
    scored = {}
    for d in a.search:
        for f in glob.glob(str(Path(d) / "search-*.json")):
            scored.setdefault(re.search(r"search-(054m53x\d+y\d+)", f).group(1), "search:" + Path(d).name)
    for p in sorted(glob.glob(str(ROOT / "review_records" / "mac_batch*" / "lens-status.json"))):
        for c in json.loads(Path(p).read_text()).get("cells_scored", []):
            scored.setdefault(c, Path(p).parent.name)
    cats = {}
    for d in a.data:
        for f in glob.glob(str(Path(d) / "*_f146_cat.parquet")):
            cats.setdefault(re.search(r"_(054m53x\d+y\d+)_", f).group(1), f)
    hosts, missing = [], []
    cols = ["label", "ra", "dec", "x_centroid", "y_centroid", "kron_abmag", "is_extended"]
    for cell in sorted(scored):
        if cell not in cats:
            missing.append({"cell": cell, "scored_by": scored[cell]})
            continue
        t = pq.read_table(cats[cell], columns=cols)
        cat = {k: np.asarray(t.column(k)) for k in cols}
        for i in EH.added_hosts_v2(cat):
            hosts.append({"cell": cell, "label": int(cat["label"][i]), "ra": float(cat["ra"][i]),
                          "dec": float(cat["dec"][i]), "x": float(cat["x_centroid"][i]),
                          "y": float(cat["y_centroid"][i]), "mag": float(cat["kron_abmag"][i]),
                          "scored_by": scored[cell]})
    out = {"selection": "is_extended and finite F146 kron AB < 15 (v2 amendment D4 top-up)",
           "n_scored_cells": len(scored), "n_cells_with_catalogue": len(scored) - len(missing),
           "n_hosts": len(hosts), "hosts": hosts, "missing_catalogue": missing}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("scored cells %d; catalogue local %d; bright hosts %d; missing catalogues %d: %s" % (
        len(scored), len(scored) - len(missing), len(hosts), len(missing), " ".join(m["cell"] for m in missing)))


if __name__ == "__main__":
    main()
