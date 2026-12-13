"""Add pixel signatures S2 and S4 to run_v3 records (PREDECLARATION_v3.md amendment A-2).

For each record: the frozen signatures/stamps.residual_stamp of the record's own pixels (v2 stage-1 host model
subtracted), with an injection re-rendered exactly as run_v3.py did (same seeds, same partner PSF), then the frozen
signatures/sigs.py Prep + s2 + s4. The re-rendered injection's truth is checked against the record's stored truth
(theta_E, source offset); a mismatch is an error, never silently accepted. S5 and S7 are not computed.

  python add_sigs_v3.py --data DIR --cell C --cache DIR --in RUN.jsonl --out RUN_sigs.jsonl [--part k/n]
numpy + scipy only. Resumable by key.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "signatures"))
import v3core as W          # noqa: E402,F401  (path setup)
import v2core as V          # noqa: E402
import inject_v2 as I2      # noqa: E402
import inject_v3 as I3      # noqa: E402
import stamps as ST         # noqa: E402  (frozen signatures pipeline)
import sigs as SG           # noqa: E402

SEEDS = {"train": 20261216, "heldout": 20261217}


def jdump(o):
    return json.dumps(o, default=lambda v: v.item() if hasattr(v, "item") else str(v))


def signatures(ctx, x, y, inject=None):
    t = time.time()
    st, meta = ST.residual_stamp(ctx, x, y, inject)
    if st is None:
        return {"status": str(meta), "seconds": time.time() - t}
    p = SG.Prep(st, meta)
    out = {"status": "ok"}
    out.update(SG.s2(p))
    out.update(SG.s4(p))
    out["seconds"] = time.time() - t
    return out


def reinject(ctx, rec, psfs):
    typ, i, k = rec["key"].split(":")
    i = int(i)
    cx, cy = int(rec["cell"][-5:-3]), int(rec["cell"][-2:])
    seed = SEEDS[rec["split"]]
    if typ == "inj":
        te = float(k)
        r2 = np.random.default_rng([seed, cx, cy, i, int(round(te * 100))])
    else:
        r2 = np.random.default_rng([seed, cx, cy, i, 1000 + int(k)])
        te = I3.draw_theta_real(r2)
    stamps, p, _ = I3.injection_for_host(ctx, i, te, r2, psfs)
    tr = rec["truth"]
    for key in ("theta_e", "bx", "by"):
        if key in tr and abs(float(tr[key]) - float(p[key])) > 1e-9:
            raise RuntimeError("re-rendered injection differs from the record (%s %s: %s vs %s)"
                               % (rec["key"], key, p[key], tr[key]))
    return stamps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    k, n = (int(v) for v in a.part.split("/"))
    recs = [json.loads(l) for l in Path(a.inp).read_text().splitlines() if l.strip()]
    recs = [r for j, r in enumerate(recs) if j % n == k and r["cell"] == a.cell]
    out = Path(a.out)
    done = {json.loads(l)["key"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    ctx = V.CellContext(a.data, a.cell, cache_dir=a.cache)
    psfs, _ = I2.partner_psf(ctx, a.cache)
    t0 = time.time()
    with open(out, "a") as fh:
        for m, r in enumerate(recs):
            if r["key"] in done:
                continue
            inj = reinject(ctx, r, psfs) if r["type"] in ("inj", "inj_real") else None
            r["sigs"] = signatures(ctx, r["host"]["x"], r["host"]["y"], inj)
            fh.write(jdump(r) + "\n")
            fh.flush()
            print("%s %d/%d %s %.0f s (total %.0f s)" % (a.cell, m + 1, len(recs), r["key"], r["sigs"]["seconds"],
                                                         time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
