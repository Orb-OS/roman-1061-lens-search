"""Streaming full-field runner: per skycell, fetch its five coadds + F146 catalogue (paced, hashed, resumable),
then score it (search.py) in a process pool whose workers run under netguard (no network). Fetch streams run in
threads with shared start pacing.

Stops (each recorded as stop_reason; queued cells are cancelled, nothing hangs):
- deadline: --deadline-s is required; enforced before each cell, before each fetch attempt and inside the read
  loop; scoring not yet started is cancelled; scoring in flight finishes (one cell, ~4 min);
- byte_budget (--max-gb) and disk_floor (--min-free-gb, counting bytes reserved by every active stream);
- pool_broken: a scoring worker died; no further cells are fetched.
--delete-after: once a cell's search JSON is written, unlink only the coadd files this run fetched for that cell,
  each by its recorded path after a realpath check that it is inside --data; each deletion is logged with its sha.
--done FILE: cells already scored (one per line, from returned results); they are skipped.

Usage: python run_field.py --data DIR --out DIR --deadline-s N [--cells a,b] [--done FILE] [--workers 4]
                           [--streams 2] [--max-gb 235] [--min-free-gb 40] [--delete-after]
"""
import argparse
import json
import multiprocessing
import os
import re
import shutil
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import fetch
import netguard
import search

KINDS = ("f146_cat", "f062_coadd", "f106_coadd", "f146_coadd", "f158_coadd", "f213_coadd")
CELL_RE = re.compile(r"054m53x\d\dy\d\d")


def cell_files(inv, cell):
    out = []
    for fn, p in inv.items():
        m = fetch.NAME_RE.fullmatch(fn)
        if m and fn.split("_")[3] == cell and fn.split("_")[4] + "_" + m.group(1).split(".")[0] in KINDS:
            out.append((fn, p["size"]))
    return sorted(out)


def _orphan_watch(parent):
    """Exit when the parent dies: getppid changes on POSIX (reparenting); the multiprocessing parent sentinel
    covers Windows, which does not reparent."""
    pp = multiprocessing.parent_process()
    while True:
        time.sleep(5)
        if os.getppid() != parent or (pp is not None and not pp.is_alive()):
            os._exit(3)


class SubprocessForbidden(RuntimeError):
    pass


def _forbid_subprocesses():
    """Security (11 Dec): scoring workers spawn no subprocesses. Any attempt raises."""
    import subprocess

    def refuse(*a, **k):
        raise SubprocessForbidden("subprocess creation is forbidden in scoring workers")
    subprocess.Popen.__init__ = refuse
    for name in ("fork", "forkpty", "posix_spawn", "posix_spawnp", "system", "popen", "spawnv", "spawnve",
                 "spawnl", "spawnle", "execv", "execve"):
        if hasattr(os, name):
            setattr(os, name, refuse)


def worker_init(parent):
    """Scoring worker: network guard first, then exit if the parent dies (no orphan keeps running or writing)."""
    netguard.install()
    _forbid_subprocesses()
    threading.Thread(target=_orphan_watch, args=(parent,), daemon=True).start()


def score(data, cell, out):
    return search.run_cell(data, cell, out)


def safe_delete(data, recs):
    """Unlink each recorded coadd path, only if its realpath is a direct child of data. Returns log entries."""
    root = os.path.realpath(data)
    logged = []
    for r in recs:
        p = os.path.realpath(os.path.join(data, r["name"]))
        if os.path.dirname(p) != root or not r["name"].endswith("_coadd.asdf"):
            logged.append({"name": r["name"], "deleted": False, "reason": "outside data dir or not a coadd"})
            continue
        if os.path.isfile(p):
            os.unlink(p)
            logged.append({"name": r["name"], "sha256": r["sha256"], "deleted": True})
    return logged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cells", default="")
    ap.add_argument("--done", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--max-gb", type=float, default=235.0)
    ap.add_argument("--min-free-gb", type=float, default=40.0)
    ap.add_argument("--delete-after", action="store_true")
    ap.add_argument("--deadline-s", type=float, required=True)
    a = ap.parse_args()
    if a.deadline_s <= 0:
        raise SystemExit("--deadline-s must be > 0")
    a.data, a.out = a.data.resolve(), a.out.resolve()
    t_start, deadline = time.monotonic(), time.time() + a.deadline_s
    a.data.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    inv = fetch.load_inventory()
    all_cells = sorted({fn.split("_")[3] for fn in inv if fetch.NAME_RE.fullmatch(fn)})
    cells = [c for c in a.cells.split(",") if c] or all_cells
    unknown = [c for c in cells if not CELL_RE.fullmatch(c) or c not in all_cells]
    if unknown:
        raise SystemExit("refusing cells not in the inventory: %r" % unknown)
    done = set()
    if a.done:
        done = {ln.strip() for ln in a.done.read_text().splitlines() if ln.strip()}
    todo = [c for c in cells if c not in done and not (a.out / ("search-%s.json" % c)).exists()]
    lock, log_lock = threading.Lock(), threading.Lock()
    state = {"bytes": 0.0, "reserved": 0.0, "stop": None}
    log = open(a.out / "run-log.jsonl", "a")

    def emit(rec):                       # never called while holding `lock`
        with log_lock:
            rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            line = json.dumps(rec, default=float)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

    def stop(reason):
        with lock:
            state["stop"] = state["stop"] or reason

    pool = ProcessPoolExecutor(a.workers, initializer=worker_init, initargs=(os.getpid(),))
    futures = []

    def on_scored(f, c, recs):
        try:
            s = f.result()
        except BrokenProcessPool as e:
            stop("pool_broken")
            emit({"cell": c, "status": "score_error", "error": repr(e)})
            return
        except BaseException as e:      # includes CancelledError
            emit({"cell": c, "status": "score_error", "error": repr(e)})
            return
        if a.delete_after and s.get("status") == "ok":
            s["deleted"] = safe_delete(str(a.data), recs)
        emit(s)

    def do_cell(c, ledger):
        files = cell_files(inv, c)
        need = sum(s or 0 for _, s in files)
        reason = None
        with lock:
            if state["stop"]:
                return
            if time.time() > deadline:
                reason = "deadline"
            elif state["bytes"] + need > a.max_gb * 1e9:
                reason = "byte_budget"
            elif shutil.disk_usage(a.data).free - state["reserved"] < a.min_free_gb * 1024 ** 3 + need:
                reason = "disk_floor"
            if reason:
                state["stop"] = reason
            else:
                state["bytes"] += need
                state["reserved"] += need
        if reason:
            emit({"cell": c, "status": "not_started", "reason": reason})
            return
        recs, bad = [], []
        try:
            for fn, size in files:
                info, _ = fetch.fetch_one(fn, size, a.data, ledger, 0.0, deadline=deadline)
                (bad if "error" in info else recs).append(info)
        finally:
            with lock:
                state["reserved"] -= need
        if bad:
            if any(str(b.get("error", "")).startswith("DeadlineReached") for b in bad):
                stop("deadline")
            emit({"cell": c, "status": "fetch_failed", "files": bad})
            return
        emit({"cell": c, "status": "fetched"})
        with lock:
            if state["stop"] in ("deadline", "pool_broken"):
                return
        try:
            fut = pool.submit(score, str(a.data), c, str(a.out))
        except (BrokenProcessPool, RuntimeError) as e:
            stop("pool_broken")
            emit({"cell": c, "status": "score_error", "error": repr(e)})
            return
        futures.append(fut)
        fut.add_done_callback(lambda f, c=c, recs=recs: on_scored(f, c, recs))

    with open(a.data / "fetch-ledger.jsonl", "a") as ledger, ThreadPoolExecutor(a.streams) as tp:
        list(tp.map(lambda c: do_cell(c, ledger), todo))
    while any(not f.done() for f in futures):
        if time.time() > deadline:
            stop("deadline")
            for f in futures:
                f.cancel()               # cancels scoring not yet started
            break
        time.sleep(2)
    pool.shutdown(wait=True, cancel_futures=True)
    scored = sorted(p.stem.replace("search-", "") for p in a.out.glob("search-*.json"))
    emit({"status": "run_end", "cells_requested": len(cells), "cells_skipped_done": len([c for c in cells if c in done]),
          "cells_scored": len([c for c in cells if c in scored]), "stop_reason": state["stop"],
          "requests": fetch._REQUESTS[0], "seconds": round(time.monotonic() - t_start)})


if __name__ == "__main__":
    main()
