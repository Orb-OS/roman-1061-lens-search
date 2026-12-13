"""T4 (report only): v2.2 Delta BIC on the same T2 injections and on a seeded sample of held-out null hosts.

v2core.process (one v2.1/v2.2 fit, unchanged) is run on a small window cut from the loaded cell, so worker processes
do not each hold a whole cell. Injection stamps are regenerated from the T2 plan (same seeds, same injector, same
partner PSF), so they are the same pixels B1 scored.

  python -I t4_v2.py --nulls 300 --out t4_v2.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_b1 as R      # noqa: E402  (paths, hygiene, pool)
import numpy as np

SEED_T4 = 20261212 + 4
W = 113                  # window half-size (px): v2 HALF 109 + 4


class WinCell:
    def __init__(self, img, err, stack, stack_err):
        self.img, self.err, self.stack, self.stack_err = img, err, stack, stack_err
        self.shape = stack.shape
        self.pix = R.B.PIX

    def cutout(self, arr, x, y, half_px):
        import cell as C
        return C.Cell.cutout(self, arr, x, y, half_px)


class WinCtx:
    def __init__(self, cell, bands, noise, psf, name):
        self.cell, self.bands, self.noise, self.psf, self.name = cell, bands, noise, psf, name


def v2work(task):
    import v2core as V
    t0 = time.time()
    ctx = WinCtx(WinCell(task["img"], task["err"], task["stack"], task["stack_err"]), task["bands"], task["noise"],
                 task["psf"], task["cell"])
    try:
        rec = V.process(ctx, task["x"], task["y"], inject=task.get("inject"), do_checks=False)
    except Exception as e:      # recorded, not fatal
        rec = {"status": "error: %s" % e}
    out = {k: rec.get(k) for k in ("status", "screened", "score", "theta_e", "dchi2")}
    out.update(name=task["name"], meta=task["meta"], seconds=time.time() - t0, peak_mb=R.peak_mb())
    return out


def window_task(ctx, x, y, name, meta, inject=None):
    cl = ctx.cell
    xi, yi = int(round(x)), int(round(y))
    sl = (slice(yi - W, yi + W + 1), slice(xi - W, xi + W + 1))
    if yi - W < 0 or xi - W < 0 or yi + W + 1 > cl.shape[0] or xi + W + 1 > cl.shape[1]:
        return None
    return dict(name=name, meta=meta, cell=ctx.name, bands=ctx.bands, noise=ctx.noise, psf=ctx.psf,
                img={b: np.array(cl.img[b][sl]) for b in ctx.bands}, err={b: np.array(cl.err[b][sl]) for b in ctx.bands},
                stack=np.array(cl.stack[sl]), stack_err=np.array(cl.stack_err[sl]),
                x=x - (xi - W), y=y - (yi - W), inject=inject)


def run_pool(tasks, out_path, dn):
    import multiprocessing as mp
    out = open(out_path, "a")
    pool = mp.Pool(R.MAX_WORKERS, initializer=R._winit)
    pend = []
    try:
        for t in tasks:
            if t is None or t["name"] in dn:
                continue
            while len(pend) > R.MAX_WORKERS:
                pend = drain(pend, out)
            pend.append(pool.apply_async(v2work, (t,)))
        while pend:
            pend = drain(pend, out)
    finally:
        pool.close()
        pool.join()
        out.close()


def drain(pend, out):
    keep = []
    for r in pend:
        if r.ready():
            rec = r.get()
            out.write(R.jdump(rec) + "\n")
            out.flush()
            print(rec["name"], rec["status"], rec.get("score"), "%.0fs" % rec["seconds"], rec["peak_mb"], flush=True)
        else:
            keep.append(r)
    if len(keep) == len(pend):
        time.sleep(0.5)
    return keep


def main():
    import gc
    import inject_v2 as I2
    import inject_v3 as I3
    import v2core as V
    R.below_normal()
    ap = argparse.ArgumentParser()
    ap.add_argument("--nulls", type=int, default=300)
    ap.add_argument("--heldout", default="heldout_nulls.jsonl")
    ap.add_argument("--out", default="t4_v2.jsonl")
    a = ap.parse_args()
    out = R.OUT / a.out
    dn = R.done(out)
    plan = json.loads((R.OUT / "t2_plan.json").read_text())
    # seeded null sample from the held-out B1 null hosts (non-edge, non-excluded)
    keys = []
    for line in open(R.OUT / a.heldout):
        rec = json.loads(line)
        if rec["meta"]["lens_excluded"]:
            continue
        keys += [h["key"] for h in rec["hosts"] if not h["edge"]]
    keys = sorted(keys)
    rng = np.random.default_rng(SEED_T4)
    sample = set(np.array(keys)[rng.choice(len(keys), size=min(a.nulls, len(keys)), replace=False)].tolist())
    print("T4 v2: %d injections, %d null hosts (of %d)" % (len(plan["injections"]), len(sample), len(keys)), flush=True)
    injs = {i["id"]: i for i in plan["injections"]}
    for cell in R.S.HELD_CELLS:
        ctx = R.load_ctx(cell)
        psfs, partner = I2.partner_psf(ctx, str(R.CACHE))
        lab2i = {int(l): i for i, l in enumerate(ctx.cat["label"])}

        def tasks():
            for r in plan["runs"]:
                if r["cell"] != cell:
                    continue
                for iid in r["inj_ids"]:
                    inj = injs[iid]
                    name = "v2inj%04d" % iid
                    if name in dn:
                        continue
                    rng_i = np.random.default_rng(inj["seed"])
                    te = inj["theta_e"] if inj["set"] == "sim" else I3.draw_theta_real(rng_i)
                    stamps, p, (x, y) = I3.injection_for_host(ctx, lab2i[inj["label"]], te, rng_i, psfs)
                    yield window_task(ctx, x, y, name, dict(id=iid, kind="inj", theta_e=te), inject=stamps)
            for i, l in enumerate(ctx.cat["label"]):
                key = "%s_%d" % (cell, int(l))
                if key in sample and ("v2null_" + key) not in dn:
                    yield window_task(ctx, float(ctx.cat["x_centroid"][i]), float(ctx.cat["y_centroid"][i]),
                                      "v2null_" + key, dict(key=key, kind="null"))
        run_pool(tasks(), out, dn)
        del tasks, ctx
        gc.collect()


if __name__ == "__main__":
    main()
