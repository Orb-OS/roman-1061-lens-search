"""Read-only inventory of public Roman programme 1061 (Abell 3128) products from the MAST Roman mission search.

Standard library only. Writes inventory/1061-rows.json (every row, paged) and inventory/1061-summary.json.
Usage: python inventory.py [--out DIR]
"""
import argparse
import hashlib
import json
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

URL = "https://mast.stsci.edu/search/roman/api/v0.1/search"
UA = "Roman-archival-evaluation/1.1"
PAGE = 500


def post(body):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "inventory")
    ap.add_argument("--program", default="1061")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, offset, total = [], 0, None
    while True:
        for attempt in range(5):
            try:
                d = post({"columns": ["*"], "conditions": [{"program": a.program}], "limit": PAGE, "offset": offset})
                break
            except Exception:
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit("MAST search failed at offset %d" % offset)
        total = d["totalResults"]
        rows += d["results"]
        offset += len(d["results"])
        time.sleep(2)
        if not d["results"] or offset >= total:
            break
    keys = [r["fileSetName"] + "|" + str(r.get("fileType")) for r in rows]
    if len(set(keys)) != len(keys):
        print("WARNING duplicate rows across pages", len(keys) - len(set(keys)))
    raw = json.dumps(rows, indent=0, sort_keys=True).encode()
    (a.out / ("%s-rows.json" % a.program)).write_bytes(raw)
    summ = defaultdict(Counter)
    for r in rows:
        summ[(r["productLevel"], r["dataset_category"], r["optical_element"])][r.get("fileType")] += 1
    out = {"utc": datetime.now(timezone.utc).isoformat(), "source": URL, "program": a.program,
           "totalResults": total, "rows": len(rows), "rows_sha256": hashlib.sha256(raw).hexdigest(),
           "groups": [{"level": k[0], "category": k[1], "filter": k[2], "fileTypes": dict(v)}
                      for k, v in sorted(summ.items(), key=lambda kv: tuple(map(str, kv[0])))]}
    (a.out / ("%s-summary.json" % a.program)).write_text(json.dumps(out, indent=1))
    # Pass 2: product files of every L3 skycell dataset (coadd, catalogue, segmentation, previews).
    sky = sorted({r["fileSetName"] for r in rows if r["dataset_category"] == "skycell"})
    prods = []
    for i in range(0, len(sky), 20):
        for attempt in range(5):
            try:
                req = urllib.request.Request(URL.rsplit("/", 1)[0] + "/post_list_products",
                                             data=json.dumps({"dataset_ids": sky[i:i + 20]}).encode(), method="POST",
                                             headers={"Content-Type": "application/json", "User-Agent": UA})
                with urllib.request.urlopen(req, timeout=120) as r:
                    prods += [{k: p.get(k) for k in ("dataset", "filename", "size", "type", "file_suffix",
                                                       "calibration_software_version", "access")}
                              for p in json.loads(r.read())["products"]]
                break
            except Exception:
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit("product listing failed at batch %d" % i)
        time.sleep(2)
    raw = json.dumps(prods, indent=0, sort_keys=True).encode()
    (a.out / ("%s-skycell-products.json" % a.program)).write_bytes(raw)
    tot = defaultdict(lambda: [0, 0])
    for p in prods:
        key = p["dataset"].split("_")[-1] + p["file_suffix"]
        tot[key][0] += 1
        tot[key][1] += p["size"] or 0
    out["skycell_datasets"] = len(sky)
    out["skycell_products_sha256"] = hashlib.sha256(raw).hexdigest()
    out["skycell_product_totals"] = {k: {"files": v[0], "bytes": v[1]} for k, v in sorted(tot.items())}
    (a.out / ("%s-summary.json" % a.program)).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["skycell_product_totals"], indent=1))


if __name__ == "__main__":
    main()
