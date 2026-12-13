"""Run detector v2 on one cell: realistic injections, non-lens hosts and known ECLIPSE A/B lenses. Writes JSONL.

Usage:
  python run_v2.py --data DIR --cell 054m53x60y62 --split train --out FILE.jsonl [--n-inj-hosts 30] [--n-reps 2]
                   [--n-null-all 60] [--cache DIR] [--prep-only]
Resumable: records already present in --out (by key) are skipped. One process, one cell in memory (~1.5 GB).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import inject_v2 as I
import v2core as V

SEEDS = {"train": 20261214, "heldout": 20261215}


def jdump(o):
    return json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--split", choices=list(SEEDS), required=True)
    ap.add_argument("--out")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--n-inj-hosts", type=int, default=30)
    ap.add_argument("--n-reps", type=int, default=2)
    ap.add_argument("--n-null-all", type=int, default=60)
    ap.add_argument("--prep-only", action="store_true")
    a = ap.parse_args()
    ctx = V.CellContext(a.data, a.cell, cache_dir=a.cache)
    if a.prep_only:
        print(a.cell, "context cached", round(ctx.load_seconds, 1), "s", json.dumps(ctx.psf_info))
        return
    cx, cy = int(a.cell[-5:-3]), int(a.cell[-2:])
    rng = np.random.default_rng([SEEDS[a.split], cx, cy])
    psfs, psf_src = I.partner_psf(ctx, a.cache)
    out = Path(a.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    fh = open(out, "a")

    def emit(key, rec):
        rec["key"] = key
        rec["cell"] = a.cell
        rec["split"] = a.split
        fh.write(jdump(rec) + "\n")
        fh.flush()

    # known ECLIPSE grade A/B lenses in this cell
    for ra, dec, uid, grade in I.eclipse_positions():
        if grade not in ("A", "B"):
            continue
        x, y = ctx.cell.sky_to_pix(ra, dec)
        x, y = float(x), float(y)
        if not (np.isfinite(x) and 0 < x < ctx.cell.shape[1] and 0 < y < ctx.cell.shape[0]):
            continue
        key = "known:" + uid
        if key in done:
            continue
        r = V.process(ctx, x, y)
        emit(key, {"type": "known", "id": uid, "grade": grade, "ra": ra, "dec": dec, "x": x, "y": y, "res": r})
        print(key, r.get("score"), r.get("theta_e"), flush=True)

    hosts, cols = I.matched_hosts(ctx)
    pick = rng.choice(len(hosts), size=min(a.n_inj_hosts, len(hosts)), replace=False)
    allh = I.all_hosts(ctx)
    nulls = rng.choice(allh, size=min(a.n_null_all, len(allh)), replace=False)
    per = int(np.ceil(len(nulls) / max(len(pick), 1)))
    t0 = time.time()
    nn = 0
    for hi, j in enumerate(pick):
        i = int(hosts[j])
        x, y = float(ctx.cat["x_centroid"][i]), float(ctx.cat["y_centroid"][i])
        hostinfo = {"label": int(ctx.cat["label"][i]), "mag_f146": float(ctx.cat["kron_abmag"][i]),
                    "core_c062_146": float(cols[j]), "x": x, "y": y}
        key = "nullm:%d" % i
        if key not in done:
            emit(key, {"type": "null_matched", "host": hostinfo, "res": V.process(ctx, x, y)})
        for te in I.THETA_GRID:
            for rep in range(a.n_reps):
                # one generator per (host, theta_E, rep): deterministic and resumable
                r2 = np.random.default_rng([SEEDS[a.split], cx, cy, i, int(te * 10), rep])
                key = "inj:%d:%.1f:%d" % (i, te, rep)
                if key in done:
                    continue
                stamps, p, _ = I.injection_for_host(ctx, i, te, r2, psfs)
                res = V.process(ctx, x, y, inject=stamps)
                emit(key, {"type": "inj", "host": hostinfo, "truth": p, "psf_render": psf_src, "res": res})
        for k in nulls[hi * per:(hi + 1) * per]:
            k = int(k)
            key = "nulla:%d" % k
            if key in done:
                continue
            x2, y2 = float(ctx.cat["x_centroid"][k]), float(ctx.cat["y_centroid"][k])
            emit(key, {"type": "null_all", "host": {"label": int(ctx.cat["label"][k]),
                                                    "mag_f146": float(ctx.cat["kron_abmag"][k]), "x": x2, "y": y2},
                       "res": V.process(ctx, x2, y2)})
            nn += 1
        print("%s host %d/%d done, %.0f s" % (a.cell, hi + 1, len(pick), time.time() - t0), flush=True)
    fh.close()


if __name__ == "__main__":
    main()
