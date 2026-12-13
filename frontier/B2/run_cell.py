"""Per-cell worker: host table + baseline (un-injected) statistic for every host, then an injection job list.

usage: python -I run_cell.py <cell> [jobs.jsonl out.jsonl]
Baseline -> WORK/base_<cell>.npz (scalars only). Jobs: one json per line {id, hidx, theta_e, seed}; results are
appended to out.jsonl and the run resumes past ids already written. Evaluation cells are refused until the freeze
record (frontier/B2/FREEZE.json) exists, so nothing on the held-out cells is scored before the estimator is frozen.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2core as B  # noqa: E402
import numpy as np  # noqa: E402


def main():
    B.set_low_priority()
    B.check_disk()
    cell = sys.argv[1]
    if cell in B.EVAL_CELLS and not (B.HERE / "FREEZE.json").exists():
        raise SystemExit("refused: %s is a held-out cell and FREEZE.json does not exist" % cell)
    t0 = time.time()
    lcell = B.LightCell(cell)
    cat = B.C.load_catalogue(lcell.catfile)
    sig = B.sig_px_for(cell)
    bp = B.WORK / ("base2_%s.npz" % cell)
    if bp.exists():
        ht = dict(np.load(bp))
    else:
        ht = B.host_table(lcell, cat)
        st = [B.host_stat(lcell, x, y, sig) for x, y in zip(ht["x"], ht["y"])]
        ht["status"] = np.array([s[1] for s in st], dtype=np.int64)
        (B.WORK / ("base2_%s_segs.json" % cell)).write_text(json.dumps([s[0] for s in st]))
        np.savez(bp, **ht)
    log = {"cell": cell, "n_hosts": int(len(ht["x"])), "baseline_s": time.time() - t0}
    if len(sys.argv) > 3:
        jobs = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines() if l.strip()]
        outp = Path(sys.argv[3])
        done = set()
        if outp.exists():
            done = {json.loads(l)["id"] for l in outp.read_text().splitlines() if l.strip()}
        psfs, _ = B.load_psf(B.PSF_PARTNER[cell])
        t1 = time.time()
        n = 0
        with open(outp, "a") as fo:
            for j in jobs:
                if j["id"] in done:
                    continue
                i = int(j["hidx"])
                rng = np.random.default_rng(int(j["seed"]))
                stamps, p = B.render_injection(lcell, ht["x"][i], ht["y"][i], float(j["theta_e"]), float(ht["q"][i]),
                                               float(ht["phi"][i]), rng, psfs)
                segs, s = B.host_stat(lcell, ht["x"][i], ht["y"][i], sig, stamps)
                fo.write(json.dumps({"id": j["id"], "hidx": i, "theta_e": float(j["theta_e"]), "segs": segs,
                                     "status": s, "mag_src": p["mag_f146"]}) + "\n")
                n += 1
                if n % 200 == 0:
                    fo.flush()
                    B.check_disk()
        log.update(n_jobs=n, jobs_s=time.time() - t1)
    log["peak_rss_mb"] = B.peak_rss_mb()
    with open(B.WORK / "run_log.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    print(json.dumps(log))


if __name__ == "__main__":
    main()
