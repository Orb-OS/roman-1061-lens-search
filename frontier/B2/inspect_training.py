"""Training-only look at the null and bank statistic distributions (to check the bins before the freeze)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2core as B      # noqa: E402
import estimator as E   # noqa: E402
import mocks as MK      # noqa: E402
import numpy as np      # noqa: E402

for c in B.TRAIN_CELLS:
    b = MK.load_base(c)
    pm = MK.pool_mask(b)
    A, R, m = b["A"][pm], b["R"][pm], b["mag"][pm]
    print(c, "pool", pm.sum(), "status!=0", (b["status"] != 0).sum(), "near_known", (b["known_d_as"] < 8).sum(),
          "A>0 frac %.3f" % (A > 0).mean(), "A pct50/90 of A>0", np.percentile(A[A > 0], [50, 90]).round(1) if (A > 0).any() else None,
          "mag bins", np.bincount(E.mag_bin(m), minlength=E.NM))
    print("  null counts\n", E.counts(m, A, R).astype(int))
    p = B.WORK / ("bank_%s.jsonl" % c)
    if p.exists():
        rs = list(MK.read_results(p).values())
        bA = np.array([r["A"] for r in rs]); bR = np.array([r["R"] for r in rs]); bt = np.array([r["theta_e"] for r in rs])
        bm = b["mag"][[r["hidx"] for r in rs]]
        print("  bank n", len(rs), "A>0 frac %.3f" % (bA > 0).mean())
        for lo, hi in ((0.5, 0.8), (0.8, 1.2), (1.2, 1.8), (1.8, 2.5)):
            s = (bt >= lo) & (bt < hi)
            if s.any():
                print("   te %.1f-%.1f n %d A>0 %.2f medR %.2f" % (lo, hi, s.sum(), (bA[s] > 0).mean(), np.median(bR[s][bA[s] > 0]) if (bA[s] > 0).any() else -1))
        print("  bank counts\n", E.counts(bm, bA, bR).astype(int))
