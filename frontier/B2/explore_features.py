"""Training cells only: compare candidate per-host segment selections by how well they separate lensed bank hosts
from null hosts (pass rate in each, per training cell). Used once to choose estimator.SEG_RULE before the freeze."""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2core as B      # noqa: E402
import mocks as MK      # noqa: E402
import numpy as np      # noqa: E402

K = {k: i for i, k in enumerate(B.SEG_KEYS)}


def passes(seg, cco, cs, amin):
    r = seg[K["radius"]]
    ok = seg[K["sn_int"]] >= amin and seg[K["curv_centre_off"]] <= cco * r
    if cs is not None:
        c = seg[K["counter_sn"]]
        ok = ok and c is not None and c >= cs
    return ok


data = {}
for c in B.TRAIN_CELLS:
    b = MK.load_base(c)
    pm = MK.pool_mask(b)
    nulls = [b["segs"][i] for i in np.nonzero(pm)[0]]
    bank = [r["segs"] for r in MK.read_results(B.WORK / ("bank2_%s.jsonl" % c)).values() if r["status"] == 0]
    data[c] = (nulls, bank)

rows = []
for cco, cs, amin in itertools.product((9.0, 1.0, 0.6, 0.4, 0.25), (None, 2.0, 3.0, 4.0), (0.0, 30.0, 100.0)):
    per = {}
    for c, (nulls, bank) in data.items():
        p0 = np.mean([any(passes(s, cco, cs, amin) for s in h) for h in nulls])
        p1 = np.mean([any(passes(s, cco, cs, amin) for s in h) for h in bank])
        per[c] = (p0, p1)
    p0s = np.array([v[0] for v in per.values()])
    p1s = np.array([v[1] for v in per.values()])
    # separation for a 2% field of 2000 hosts: excess / sqrt(null + (cell-to-cell spread x null)^2)
    M, N = 2000, 40
    spread = p0s.std() / max(p0s.mean(), 1e-9)
    nul = M * p0s.mean()
    sep = N * (p1s.mean() - p0s.mean()) / np.sqrt(max(nul, 1) + (spread * nul) ** 2)
    rows.append({"cco": cco, "cs": cs, "amin": amin, "p0": p0s.round(3).tolist(), "p1": p1s.round(3).tolist(),
                 "spread": round(float(spread), 3), "sep2pc": round(float(sep), 2)})
rows.sort(key=lambda r: -r["sep2pc"])
for r in rows[:25]:
    print(json.dumps(r))
