"""Review cutouts for a Apple M2 Max Mac batch's flagged hosts, by ranged reads of the public L3 coadds (rangecut.py).

The Apple M2 Max Mac job returns search results (batch.json) but not pixels. For every host with passes_v1 == True this writes
the review NPZ that search.py writes (as at 652bfc45): keys f062, f106, f146, f158, f213, stack; float32;
(2 * half + 1) square, with half = round(cell.HALF_AS / pix) + 10 (167 x 167 at 0.055"/px). It is centred with
cell.Cell.cutout's convention (round(x), round(y) of the catalogue centroid in batch.json). A band whose cutout falls
off the image is omitted, as search.py does. stack is cell.py's inverse-variance stack of F106, F146 and F158,
computed per pixel from the data and err cutouts with the same expressions. Because the stack is elementwise, the
cutout of the full-image stack equals the stack of the cutouts.

Output (the search_v1 layout that v2/rescore.py reads):
  <out>/search-<cell>.json             the batch's own record for the cell (summary + hosts), copied unchanged
  <out>/review/<cell>/<cell>_<label>.npz
  <out>/tables/<product>.json          walked lz4 chunk tables and the tree facts, reused by later runs
  <out>/progress.jsonl                 resumable ledger: one line per NPZ written and per cell finished
  <out>/rangecut-ledger.jsonl          every HTTP attempt (rangecut's ledger)

Small cells: with --data-dir, a cell whose 5 pinned-inventory files total under 400 MB is downloaded whole through
fetch.fetch_one (hash receipts) into --data-dir and cut locally by the same Product/host_npz code. Its .asdf files
are deleted only after every NPZ of the cell loads with the recorded keys, float32 shape and sha256, only if this
run downloaded them, only from a directory named data whose parent holds deletion-log.jsonl. Each deletion's
sha256 is appended to that log. Anything else is kept and reported in the cell line.

Network: rangecut's HttpRangeReader, so fetch.py's policy applies (pinned inventory, exact hosts, https/443,
strict redirects, no proxies, generic UA, >= 4 s between request starts, bounded retries, If-Match ETag).
Per-run request cap defaults to fetch.REQUEST_CAP. When the cap is reached the run stops cleanly; run it again to
resume.

Usage:
  python batch_cutouts.py --batch batch.json --out DIR [--cells c1 c2] [--cap N] [--check-npz REF.npz --check-key cell_label]
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import cell as C
import fetch
import rangecut as rc

BANDS = C.BANDS
DETECT = C.DETECT
SMALL_CELL_BYTES = 400_000_000      # below this inventory total for a cell's 5 files, download whole files instead
FULL_SPARE_REQUESTS = 12            # requests a whole-file download may need (MAST + S3 per attempt, with retries)
DELETION_AUTHORITY = ("Josh typed yes (relayed by the lens lead, 11 Dec 2026): delete scored public coadd .asdf in "
                      "Windows laptop scratchpad, keeping the logs")
WCS_KEYS = ("ra_ref", "dec_ref", "x_ref", "y_ref", "pixel_scale", "orientation_ref", "image_shape")


def atomic_write_bytes(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def product_names(batch_cell):
    """Product file names per band from the batch's own provenance (what the Apple M2 Max Mac job read)."""
    prov = batch_cell["summary"].get("provenance", {})
    return {b: prov[b]["file"] for b in BANDS if b in prov}


# ------------------------------------------------------------------------------------- persisted chunk tables
TABLES_DIR = [None]                 # --tables: share walked chunk tables with another output directory


def table_path(out, name):
    return Path(TABLES_DIR[0] or Path(out) / "tables") / (name + ".json")


def save_table(out, p):
    blocks = {}
    for src, b in p.blocks.items():
        blocks[str(src)] = {k: v for k, v in b.items() if k != "prefetched"}
    rec = {"name": p.r.name, "size": p.r.size, "etag": p.r.etag, "block_offsets": p.block_offsets,
           "arrays": {k: p.array_node(k) for k in ("data", "err")},
           "wcsinfo": {k: p.tree["roman"]["meta"]["wcsinfo"][k] for k in WCS_KEYS},
           "blocks": blocks, "saved": fetch.now()}
    path = table_path(out, p.r.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, json.dumps(rec, default=lambda v: list(v) if isinstance(v, tuple) else str(v)).encode())


def open_product(out, name, ledger):
    p = rc.Product(rc.HttpRangeReader(name, ledger))
    t = table_path(out, name)
    if t.exists():
        rec = json.loads(t.read_text())
        if rec["name"] != name or rec["size"] != p.r.size:
            raise ValueError("table %s does not match product %s" % (t, name))
        p.r.etag = rec["etag"]                         # If-Match: later ranges must come from the same object
        p.block_offsets = rec["block_offsets"]
        p.tree = {"roman": {"data": rec["arrays"]["data"], "err": rec["arrays"]["err"],
                            "meta": {"wcsinfo": rec["wcsinfo"]}}}
        for src, b in rec["blocks"].items():
            b["chunks"] = [tuple(c) for c in b["chunks"]]
            p.blocks[int(src)] = b
    return p


# ------------------------------------------------------------------------------------------------- cutouts
def window(x, y, half, shape):
    """cell.Cell.cutout's bounds: round(x), round(y); [c - half, c + half + 1); None if off the image."""
    xi, yi = int(round(float(x))), int(round(float(y)))
    ny, nx = shape
    x0, x1, y0, y1 = xi - half, xi + half + 1, yi - half, yi + half + 1
    if x0 < 0 or y0 < 0 or x1 > nx or y1 > ny:
        return None
    return x0, x1, y0, y1


def stack_from(img, err):
    """cell.py's inverse-variance detection stack (F106, F146, F158), same expressions, applied to cutouts."""
    shape = next(iter(img.values())).shape
    num = np.zeros(shape, np.float64)
    den = np.zeros(shape, np.float64)
    for b in DETECT:
        if b in img:
            e = err[b].astype(np.float64)
            w = np.where(np.isfinite(e) & (e > 0) & np.isfinite(img[b]), 1.0 / np.maximum(e, 1e-12) ** 2, 0)
            num += w * np.nan_to_num(img[b])
            den += w
    return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan).astype(np.float32)


def prune(p, key, keep_from_row):
    """Drop cached compressed chunks wholly above row keep_from_row (hosts are processed in row order)."""
    a = p.array_node(key)
    b = p.blocks.get(a["source"])
    if not b:
        return
    u = keep_from_row * a["shape"][1] * np.dtype(a["datatype"]).itemsize
    for i, c in enumerate(b["chunks"]):
        if c[2] + c[3] <= u:
            p._chunk_cache.pop((a["source"], i), None)


def host_npz(prods, half, h):
    img, err = {}, {}
    for b in BANDS:
        if b not in prods:
            continue
        p = prods[b]
        w = window(h["x"], h["y"], half, p.array_node("data")["shape"])
        if w is None:
            continue
        x0, x1, y0, y1 = w
        img[b] = np.array(p.read_rows("data", y0, y1)[:, x0:x1], dtype=np.float32)
        if b in DETECT:
            err[b] = np.array(p.read_rows("err", y0, y1)[:, x0:x1], dtype=np.float32)
    arrs = {b: img[b] for b in BANDS if b in img}
    if img:
        arrs["stack"] = stack_from(img, err)
    return arrs


def check_grid(prods):
    wi = {b: p.read_tree()["roman"]["meta"]["wcsinfo"] for b, p in prods.items()}
    ref = wi.get("f146") or next(iter(wi.values()))
    for b, w in wi.items():
        if not C.same_grid(w, ref):
            raise ValueError("skycell grids differ between bands: %s" % b)
    pix = float(ref["pixel_scale"]) * 3600.0
    if abs(pix - C.PIX) > 1e-4:
        raise ValueError("unexpected pixel scale %.6f" % pix)
    return pix


def download_full(names, data_dir, out):
    """Whole-file downloads through fetch.fetch_one (policy, receipts, sha256) into data_dir. Pacing is shared with
    rangecut's request starts and every attempt counts twice (MAST + S3) against the run's cap.
    Returns {band: (path, sha256, downloaded_this_run)}."""
    inv = fetch.load_inventory()
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    got = {}
    with open(Path(out) / "fetch-ledger.jsonl", "a") as led:
        for b, n in names.items():
            path = data_dir / n
            pre = path.exists()
            if rc._COUNT["cap"] - rc._COUNT["requests"] < FULL_SPARE_REQUESTS:
                raise fetch.Refused("rangecut request cap %d reached (no room for a whole-file download)" % rc._COUNT["cap"])
            wait = fetch.MIN_GAP_S - (time.monotonic() - rc._PACE[0])
            if wait > 0:
                time.sleep(wait)
            info, _ = fetch.fetch_one(n, inv[n]["size"], data_dir, led, 0.0)
            rc._PACE[0] = time.monotonic()
            rc._COUNT["requests"] += 2 * int(info.get("attempt", 1) if "error" not in info else fetch.MAX_ATTEMPTS)
            if "error" in info:
                raise RuntimeError("whole-file download failed: %s: %s" % (n, info["error"]))
            sha = fetch.sha_file(path)
            if sha != info["sha256"] or path.stat().st_size != inv[n]["size"]:
                raise RuntimeError("hash or size mismatch after download: %s" % n)
            got[b] = (path, sha, not pre)
    return got


def verify_cell_npz(out, cell, keys, half):
    """Each NPZ loads, has f062..f213 and stack (or the subset recorded), float32 (2*half+1)^2, sha as recorded."""
    rec = {}
    for l in (Path(out) / "progress.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r.get("event") == "npz":
            rec[r["key"]] = r
    n = 2 * half + 1
    for k in keys:
        f = Path(out) / "review" / cell / (k + ".npz")
        r = rec.get(k)
        if r is None or not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != r["sha256"]:
            return False
        z = np.load(f)
        if sorted(z.files) != sorted(r["bands"]) or "stack" not in z.files or len(z.files) < 2:
            return False
        if any(z[x].dtype != np.float32 or z[x].shape != (n, n) for x in z.files):
            return False
    return True


def run_cell(out, cell, rec, ledger, progress, done, only_labels=None, data_dir=None):
    flags = [h for h in rec["hosts"] if h.get("passes_v1")]
    if only_labels is not None:
        flags = [h for h in flags if int(h["label"]) in only_labels]
    names = product_names(rec)
    (Path(out) / ("search-%s.json" % cell)).write_text(json.dumps(rec))
    todo = [h for h in flags if "%s_%d" % (cell, h["label"]) not in done]
    if not todo:
        return {"cell": cell, "flags": len(flags), "written": 0, "skipped_done": len(flags)}
    t0, q0 = time.monotonic(), rc.requests_used()
    inv = fetch.load_inventory()
    inv_bytes = sum(inv[n]["size"] for n in names.values())
    full = None
    no_whole = (Path(out) / "NO_WHOLE_FILE").exists()      # operator switch: ranged reads only (disk pressure)
    if data_dir and inv_bytes < SMALL_CELL_BYTES and only_labels is None and not no_whole:
        full = download_full(names, data_dir, out)
        prods = {b: rc.Product(rc.LocalReader(full[b][0])) for b in names}
    else:
        prods = {b: open_product(out, n, ledger) for b, n in names.items()}
    b0 = 0
    pix = check_grid(prods)
    half = int(round(C.HALF_AS / pix)) + 10
    rev = Path(out) / "review" / cell
    rev.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        for h in sorted(todo, key=lambda h: h["y"]):
            key = "%s_%d" % (cell, h["label"])
            for b, p in prods.items():
                for k in ("data", "err"):
                    prune(p, k, int(round(h["y"])) - half)
            bb, qq = sum(p.r.bytes_read for p in prods.values()), rc.requests_used()
            arrs = host_npz(prods, half, h)
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrs)
            atomic_write_bytes(rev / (key + ".npz"), buf.getvalue())
            written += 1
            line = {"event": "npz", "key": key, "t": fetch.now(), "bands": sorted(arrs),
                    "shape": list(next(iter(arrs.values())).shape) if arrs else None,
                    "sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
                    "bytes_fetched": sum(p.r.bytes_read for p in prods.values()) - bb,
                    "requests": rc.requests_used() - qq}
            progress.write(json.dumps(line) + "\n")
            progress.flush()
            print(json.dumps(line), flush=True)
    finally:
        for p in prods.values():
            if p.tree is not None and isinstance(p.r, rc.HttpRangeReader):
                save_table(out, p)
    summ = {"event": "cell", "cell": cell, "t": fetch.now(), "flags": len(flags), "written": written,
            "seconds": round(time.monotonic() - t0, 1), "requests": rc.requests_used() - q0,
            "bytes_fetched": sum(p.r.bytes_read for p in prods.values()) - b0,
            "file_bytes": sum(p.r.size for p in prods.values()), "half": half,
            "mode": "whole-file" if full else "ranged"}
    if full:
        summ["bytes_fetched"] = sum(inv[n]["size"] for b, n in names.items() if full[b][2])
        keys = ["%s_%d" % (cell, h["label"]) for h in flags]
        deleted, kept = [], []
        ok = verify_cell_npz(out, cell, keys, half)
        root = Path(data_dir).resolve()
        for b, (path, sha, mine) in full.items():
            if not (ok and mine and path.resolve().parent == root and path.suffix == ".asdf" and root.name == "data"
                    and (root.parent / "deletion-log.jsonl").exists()):
                kept.append({"file": str(path), "downloaded_this_run": mine, "npz_verified": ok})
                continue
            sha_now = fetch.sha_file(path)
            size = path.stat().st_size
            path.unlink()
            entry = {"t": fetch.now(), "file": str(path), "cell": cell, "bytes": size, "sha256": sha_now,
                     "authority": DELETION_AUTHORITY, "by": "batch_cutouts.py after NPZ verification"}
            with open(root.parent / "deletion-log.jsonl", "a") as dl:
                dl.write(json.dumps(entry) + "\n")
            deleted.append(path.name)
        summ.update(npz_verified=ok, deleted=deleted, kept=kept)
    progress.write(json.dumps(summ) + "\n")
    progress.flush()
    return summ


def host_npz_with_err(prods, half, h):
    """All bands' data and err (err_<band>) plus the same stack as host_npz; omits off-image bands."""
    arrs, img, err = {}, {}, {}
    for b in BANDS:
        if b not in prods:
            continue
        p = prods[b]
        w = window(h["x"], h["y"], half, p.array_node("data")["shape"])
        if w is None:
            continue
        x0, x1, y0, y1 = w
        img[b] = np.array(p.read_rows("data", y0, y1)[:, x0:x1], dtype=np.float32)
        err[b] = np.array(p.read_rows("err", y0, y1)[:, x0:x1], dtype=np.float32)
        arrs[b], arrs["err_" + b] = img[b], err[b]
    if img:
        arrs["stack"] = stack_from(img, {b: err[b] for b in DETECT if b in err})
    return arrs


def run_single(out, cell, rec, label, cat_path, wide_half, ledger, err_half=0, err_path=None, skip_review=False):
    """One named host that need not be a v1 flag (for example a bright ECLIPSE lens host): the review NPZ in the
    flag format, a search-<cell>.json stub that lets v2/rescore.py pick it up, and optionally a wide NPZ (not in
    review/, so rescore.py never reads it)."""
    import pyarrow.parquet as pq
    t = pq.read_table(cat_path).to_pydict()
    i = t["label"].index(label)
    h = {"label": label, "ra": float(t["ra"][i]), "dec": float(t["dec"][i]), "x": float(t["x_centroid"][i]),
         "y": float(t["y_centroid"][i]), "mag_f146": float(t["kron_abmag"][i]), "status": "requested",
         "arcs": [], "passes_v1": True, "passes_v1_note": "set True in this stub only so v2/rescore.py reads the NPZ; "
                                                          "this host was not a v1 flag (not a v1 host)",
         "selection": "requested by the lens lead (bright ECLIPSE host)", "catalogue": Path(cat_path).name}
    names = product_names(rec)
    prods = {b: open_product(out, n, ledger) for b, n in names.items()}
    try:
        pix = check_grid(prods)
        half = int(round(C.HALF_AS / pix)) + 10
        key = "%s_%d" % (cell, label)
        res = {}
        if err_half:
            q0 = rc.requests_used()
            arrs = host_npz_with_err(prods, err_half, h)
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrs)
            ep = Path(err_path)
            ep.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(ep, buf.getvalue())
            res[ep.stem] = {"path": str(ep), "keys": sorted(arrs), "shape": list(arrs["stack"].shape),
                            "requests": rc.requests_used() - q0, "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}
            print(json.dumps({"event": "npz", "key": ep.stem, **res[ep.stem]}), flush=True)
        for tag, hh, d in (() if skip_review else ((key, half, Path(out) / "review" / cell),
                           ("%s_w%d" % (key, 2 * (wide_half or 0) + 1), wide_half, Path(out) / "wide" / cell))):
            if not hh:
                continue
            q0 = rc.requests_used()
            arrs = host_npz(prods, hh, h)
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrs)
            d.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(d / (tag + ".npz"), buf.getvalue())
            res[tag] = {"path": str(d / (tag + ".npz")), "bands": sorted(arrs),
                        "shape": list(next(iter(arrs.values())).shape), "requests": rc.requests_used() - q0,
                        "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}
            print(json.dumps({"event": "npz", "key": tag, **res[tag]}), flush=True)
    finally:
        for p in prods.values():
            if p.tree is not None:
                save_table(out, p)
    stub = {"summary": {**rec["summary"], "n_flag_v1": None, "stub": "single requested host; not the v1 search"},
            "hosts": [h]}
    if not skip_review:
        (Path(out) / ("search-%s.json" % cell)).write_text(json.dumps(stub))
    with open(Path(out) / "progress.jsonl", "a") as f:
        f.write(json.dumps({"event": "single", "t": fetch.now(), "key": key, "host": h, "npz": res,
                            "bytes_fetched": sum(p.r.bytes_read for p in prods.values()),
                            "requests": rc.requests_used()}) + "\n")
    return res


def wait_while_paused(out):
    """A run started while <out>/PAUSE exists waits (no requests) until it is removed, so another job can go
    between runs."""
    pause = Path(out) / "PAUSE"
    if pause.exists():
        print("paused: waiting for %s to be removed" % pause, flush=True)
    while pause.exists():
        time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", nargs="*")
    ap.add_argument("--cap", type=int, default=fetch.REQUEST_CAP)
    ap.add_argument("--data-dir", help="whole-file downloads for small cells go here (the scratchpad data/ dir); "
                                       "omit to use ranged reads for every cell")
    ap.add_argument("--only-keys", help="JSON list of cell_label keys: write only these flags (others untouched)")
    ap.add_argument("--tables", help="chunk-table directory to share (default <out>/tables)")
    ap.add_argument("--single", help="cell_label of one requested host (needs --cat); passes_v1 not required")
    ap.add_argument("--cat", help="F146 catalogue parquet holding the --single host's centroid")
    ap.add_argument("--err-half", type=int, default=0, help="--single: also write data+err_<band>+stack at this half")
    ap.add_argument("--err-out", help="--single: path of the --err-half NPZ")
    ap.add_argument("--skip-review", action="store_true", help="--single: do not (re)write the review NPZ or stub")
    ap.add_argument("--wide-half", type=int, default=0, help="also write a (2*N+1)-px NPZ under <out>/wide/")
    ap.add_argument("--check-key", help="cell_label: write only this flag (cross-check run)")
    ap.add_argument("--check-npz", help="reference NPZ to compare bit-for-bit with --check-key's output")
    ap.add_argument("--check-record", help="search-<cell>.json holding --check-key when it is not in the batch")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wait_while_paused(out)
    rc.set_request_cap(a.cap)
    TABLES_DIR[0] = a.tables
    ledger = out / "rangecut-ledger.jsonl"
    cells = json.loads(Path(a.batch).read_text())["cells"] if a.batch != "-" else {}
    if a.single:
        cell, label = a.single.rsplit("_", 1)
        run_single(out, cell, cells[cell], int(label), a.cat, a.wide_half, out / "rangecut-ledger.jsonl",
                   a.err_half, a.err_out, a.skip_review)
        print(json.dumps({"status": "complete", "requests": rc.requests_used()}), flush=True)
        return
    only = None
    if a.check_key:
        cell, label = a.check_key.rsplit("_", 1)
        if a.check_record:
            cells = {cell: json.loads(Path(a.check_record).read_text())}
        cells = {cell: cells[cell]}
        only = {int(label)}
    if a.cells:
        cells = {c: v for c, v in cells.items() if c in a.cells}
    per_cell_only = {}
    if a.only_keys:
        for k in json.loads(Path(a.only_keys).read_text()):
            c, l = k.rsplit("_", 1)
            per_cell_only.setdefault(c, set()).add(int(l))
        cells = {c: v for c, v in cells.items() if c in per_cell_only}
    progress_p = out / "progress.jsonl"
    done = set()
    if progress_p.exists():
        for l in progress_p.read_text().splitlines():
            r = json.loads(l)
            if r.get("event") == "npz" and (out / "review" / r["key"].rsplit("_", 1)[0] / (r["key"] + ".npz")).exists():
                done.add(r["key"])
    totals, status = [], "complete"
    with open(progress_p, "a") as progress:
        for cell in sorted(cells):
            rec = cells[cell]
            if rec.get("summary", {}).get("status") != "ok":
                continue
            try:
                s = run_cell(out, cell, rec, ledger, progress, done, per_cell_only.get(cell, only), a.data_dir)
            except fetch.Refused as e:
                status = "stopped: " + str(e)
                progress.write(json.dumps({"event": "stopped", "cell": cell, "t": fetch.now(), "reason": str(e)}) + "\n")
                print(status, flush=True)
                break
            totals.append(s)
            print(json.dumps(s), flush=True)
    summary = {"status": status, "cells": len(totals), "npz_written": sum(s.get("written", 0) for s in totals),
               "requests": rc.requests_used(), "bytes_fetched": sum(s.get("bytes_fetched", 0) for s in totals)}
    print(json.dumps(summary), flush=True)
    if a.check_npz:
        cell, label = a.check_key.rsplit("_", 1)
        got = np.load(out / "review" / cell / (a.check_key + ".npz"))
        ref = np.load(a.check_npz)
        res = {k: (k in got.files and got[k].dtype == ref[k].dtype and got[k].shape == ref[k].shape
                   and got[k].tobytes() == ref[k].tobytes()) for k in ref.files}
        res["same_keys"] = sorted(got.files) == sorted(ref.files)
        print(json.dumps({"check": a.check_key, "bit_identical": res}), flush=True)
        if not all(res.values()):
            sys.exit(4)
    if status != "complete":
        sys.exit(3)


if __name__ == "__main__":
    main()
