"""Feasibility timing (no test data used): load one TRAINING cell, count hosts, time the per-host statistic with
and without an injection. Writes nothing but a small json in the work folder."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2core as B  # noqa: E402
import numpy as np  # noqa: E402

B.set_low_priority()
B.check_disk()
cell = sys.argv[1] if len(sys.argv) > 1 else B.TRAIN_CELLS[0]
t0 = time.time()
lcell = B.LightCell(cell)
cat = B.C.load_catalogue(lcell.catfile)
ht = B.host_table(lcell, cat)
t_load = time.time() - t0
sig = B.sig_px_for(cell)
psfs, _ = B.load_psf(B.PSF_PARTNER[cell])
rng = np.random.default_rng(1)
n = 30
sel = rng.choice(len(ht["x"]), n, replace=False)
t1 = time.time()
base = [B.host_stat(lcell, ht["x"][i], ht["y"][i], sig) for i in sel]
t_base = (time.time() - t1) / n
t2 = time.time()
inj = []
t_r = 0
for i in sel:
    tr = time.time()
    st, p = B.render_injection(lcell, ht["x"][i], ht["y"][i], 1.0, ht["q"][i], ht["phi"][i], rng, psfs)
    t_r += time.time() - tr
    inj.append(B.host_stat(lcell, ht["x"][i], ht["y"][i], sig, st) + (p["mag_f146"],))
t_inj = (time.time() - t2) / n
out = {"cell": cell, "shape": lcell.shape, "n_hosts": len(ht["x"]), "n_known_lt8": int((ht["known_d_as"] < 8).sum()),
       "t_load_s": t_load, "t_base_s": t_base, "t_inj_s": t_inj, "t_render_s": t_r / n,
       "peak_rss_mb": B.peak_rss_mb(), "base": base, "inj": inj,
       "frac_base_A_gt0": float(np.mean([b[0] > 0 for b in base])), "frac_inj_A_gt0": float(np.mean([b[0] > 0 for b in inj]))}
(B.WORK / ("smoke_timing_%s.json" % cell)).write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k not in ("base", "inj")}))
print("base", [tuple(round(v, 2) for v in b) for b in base])
print("inj", [tuple(round(v, 2) for v in b) for b in inj])
