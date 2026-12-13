"""Residual stamp for a lens whose pixels exist only as a review NPZ cutout (L013749, 61y64; 9.2" box).

Uses v2/rescore.NpzContext exactly as v2 scored it (constant err from the cutout's sky scatter; Gaussian PSF and
default noise when no cell context cache exists: UNVERIFIED calibration) and stamps.residual_stamp. v1 is not
rerun here (the NPZ record in v2work/L013749_npz.jsonl already holds v1: no geometry-passing arc).

  python stamps_npz.py --npz FILE --key K --cell C --dx DX --dy DY --cache DIR --out DIR [--v2 SCORE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

import stamps as ST
import rescore as R          # v2/rescore.py (sys.path set by stamps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--dy", type=float, default=0.0)
    ap.add_argument("--cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--v2", type=float)
    ap.add_argument("--v1", type=float, default=0.0)
    a = ap.parse_args()
    ctx = R.NpzContext(a.npz, a.cell, a.cache)
    x, y = ctx.cell.x + a.dx, ctx.cell.y + a.dy
    st, meta = ST.residual_stamp(ctx, x, y)
    meta.update(key=a.key, type="known", cell=a.cell + "_npz", source=ctx.source, v2_score=a.v2,
                v1={"status": "ok", "max_sn_int": a.v1, "passes_v1": False}, verified=False)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / (a.cell + "_npz.npz"), **{k: np.array([v]) for k, v in st.items()})
    (Path(a.out) / (a.cell + "_npz.json")).write_text(json.dumps([meta], default=float))
    print(a.key, meta["fit_seconds"], ctx.source)


if __name__ == "__main__":
    main()
