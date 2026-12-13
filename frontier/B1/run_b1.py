"""B1 drivers. Run with the scratch venv as `python -I run_b1.py <cmd> ...` from any folder (paths are absolute).

  smoke   --cell C --patch IX IY            one patch, timing and host scores (calibration cell only)
  nulls   --cells C ... --out F.jsonl       every patch of each cell, every v1 host scored (resumable)
  inject  --out F.jsonl [--plan-only]       T2 injections into held-out hosts (plan from b1split, resumable)
  cohort  --out F.jsonl                     T3: the mac1 review cutout cohort (67 NPZ) incl. L011565
Resource rules: below-normal priority, <= 3 worker processes of 1 thread each (+ the loader), outputs under OUT.
"""
import argparse
import ctypes
import gc
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b1core as B      # noqa: E402  (sets the experiment paths)
import b1split as S     # noqa: E402
import numpy as np      # noqa: E402

SCR = Path(r"<HOME>\AppData\Local\Temp\claude\s\034032520600\scratchpad")
DATA = SCR / "data"
CACHE = SCR / "v2work"
OUT = Path(r"<WORKDIR>\frontier\B1")
COHORT = SCR / "mac1_cutouts"
ECL_L011565 = SCR / "v3work" / "ecl_cutouts" / "L011565_054m53x59y62_46_e439.npz"
NOISE_DEFAULT = {"s": 1.0, "sm_ratio": 0.58}
FWHM_DEFAULT = {"f062": 0.220, "f106": 0.232, "f146": 0.256, "f158": 0.267, "f213": 0.319, "stack": 0.251}
MAX_WORKERS = 3


# ----------------------------------------------------------------------------- process hygiene
def below_normal():
    try:
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def peak_mb():
    try:
        c = _PMC()
        c.cb = ctypes.sizeof(c)
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        f = k.K32GetProcessMemoryInfo
        f.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
        f(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize / 2 ** 20, 1)
    except Exception:
        return None


def free_gb(path="<DRIVE>\\"):
    fb = ctypes.c_ulonglong(0)
    ctypes.windll.kernel32.GetDiskFreeSpaceExW(ctypes.c_wchar_p(path), None, None, ctypes.pointer(fb))
    return fb.value / 2 ** 30


def disk_guard():
    g = free_gb()
    if g < 22.0:
        raise SystemExit("STOP: C: free %.1f GB < 22 GB" % g)
    return g


def jdump(o):
    return json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


# ----------------------------------------------------------------------------- worker
def _winit():
    below_normal()


def work(task):
    t0 = time.time()
    pt = B.patch_from_arrays(task["img"], task["err"], task["valid"], task["psfs"], task["noise"],
                             task["x0"], task["y0"], task["name"], inject=task.get("inject"))
    hosts = [(h[0], h[1] - task["x0"], h[2] - task["y0"]) for h in task["hosts"]]
    res, st = B.score_patch(pt, hosts)
    st.pop("maps", None)
    R = int(np.ceil(B.P["r_out_as"] / B.PIX))
    for r, (key, hx, hy) in zip(res, hosts):
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        disc = np.hypot(xx, yy) <= R
        iy, ix = int(round(hy)) + yy[disc], int(round(hx)) + xx[disc]
        ins = (iy >= 0) & (iy < pt.shape[0]) & (ix >= 0) & (ix < pt.shape[1])
        vf = float(pt.valid[iy[ins], ix[ins]].sum() / disc.sum())
        r["valid_frac"] = vf
        r["edge"] = vf < S.EDGE_FRAC
    st.update(seconds=time.time() - t0, peak_mb=peak_mb(), pid=os.getpid())
    return dict(name=task["name"], meta=task.get("meta"), stats=st, hosts=res)


def run_pool(tasks_iter, out_path, done_names):
    """tasks_iter yields task dicts lazily; at most MAX_WORKERS+1 in flight (memory)."""
    out = open(out_path, "a")
    pool = mp.Pool(MAX_WORKERS, initializer=_winit)
    pend = []
    n = 0
    try:
        for task in tasks_iter:
            if task["name"] in done_names:
                continue
            while len(pend) > MAX_WORKERS:
                pend = _drain(pend, out)
            pend.append(pool.apply_async(work, (task,)))
            n += 1
        while pend:
            pend = _drain(pend, out)
    finally:
        pool.close()
        pool.join()
        out.close()
    return n


def _drain(pend, out):
    keep = []
    for r in pend:
        if r.ready():
            rec = r.get()
            out.write(jdump(rec) + "\n")
            out.flush()
            print("%s n_src=%d hosts=%d %.0fs peak=%sMB loader_peak=%sMB free=%.1fGB" % (
                rec["name"], rec["stats"]["n_src"], len(rec["hosts"]), rec["stats"]["seconds"],
                rec["stats"]["peak_mb"], peak_mb(), free_gb()), flush=True)
        else:
            keep.append(r)
    if len(keep) == len(pend):
        time.sleep(0.5)
    return keep


def done(out_path):
    names = set()
    if Path(out_path).exists():
        for line in open(out_path):
            try:
                names.add(json.loads(line)["name"])
            except Exception:
                pass
    return names


# ----------------------------------------------------------------------------- cell loading
def load_ctx(cell):
    import v2core as V
    disk_guard()
    ctx = V.CellContext(str(DATA), cell, cache_dir=str(CACHE))
    if not (CACHE / ("ctx_%s.json" % cell)).exists():
        raise SystemExit("no PSF/noise cache for %s" % cell)
    return ctx


def known_px(ctx):
    import field_controls as FC
    rows, status = FC.load_known()
    out = []
    for r in rows:
        x, y = ctx.cell.sky_to_pix(r["ra"], r["dec"])
        x, y = float(x), float(y)
        if np.isfinite(x) and np.isfinite(y) and -2000 < x < 7000 and -2000 < y < 7000:
            out.append((x, y, r["id"]))
    return out, status


def cell_hosts(ctx):
    import cell as C
    cat = ctx.cat
    idx = C.select_hosts(cat)
    return [(int(cat["label"][i]), float(cat["x_centroid"][i]), float(cat["y_centroid"][i])) for i in idx]


def patch_task(ctx, box, hosts, name, inject=None, meta=None):
    cl = ctx.cell
    ix, iy, x0c, x1c, y0c, y1c = box
    ny, nx = cl.shape
    M = B.P["margin"]
    x0, x1, y0, y1 = max(0, x0c - M), min(nx, x1c + M), max(0, y0c - M), min(ny, y1c + M)
    sl = (slice(y0, y1), slice(x0, x1))
    img = {b: np.array(cl.img[b][sl]) for b in B.BANDS}
    err = {b: np.array(cl.err[b][sl]) for b in B.BANDS}
    img["stack"], err["stack"] = np.array(cl.stack[sl]), np.array(cl.stack_err[sl])
    valid = np.ones(img["stack"].shape, bool)
    for b in img:
        valid &= np.isfinite(img[b]) & np.isfinite(err[b])
    return dict(name=name, img=img, err=err, valid=valid, psfs=ctx.psf, noise=ctx.noise, x0=x0, y0=y0,
                hosts=[h for h in hosts if x0c <= h[1] < x1c and y0c <= h[2] < y1c], inject=inject, meta=meta)


def cell_patches(ctx):
    kp, _ = known_px(ctx)
    for box in S.patch_grid(ctx.cell.shape):
        excl = S.lens_excluded(box[2:], [(x, y) for x, y, _ in kp])
        yield box, excl


# ----------------------------------------------------------------------------- commands
def cmd_smoke(a):
    if S.split_of(a.cell) != "calibration":
        raise SystemExit("smoke test is on a calibration patch only")
    ctx = load_ctx(a.cell)
    hosts = cell_hosts(ctx)
    box = [b for b in S.patch_grid(ctx.cell.shape) if b[0] == a.patch[0] and b[1] == a.patch[1]][0]
    t = patch_task(ctx, box, [("%s_%d" % (a.cell, l), x, y) for l, x, y in hosts], "smoke")
    print("loader peak MB", peak_mb(), "hosts in patch", len(t["hosts"]), flush=True)
    rec = work(t)
    print(jdump(rec["stats"]))
    for h in rec["hosts"]:
        print(h["key"], round(h["score"], 2), h["edge"], h["seg"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "smoke.json").write_text(jdump(rec))


def cmd_nulls(a):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / a.out
    dn = done(out)
    for cell in a.cells:
        sp = S.split_of(cell)
        ctx = load_ctx(cell)
        hosts = [("%s_%d" % (cell, l), x, y) for l, x, y in cell_hosts(ctx)]
        print(cell, sp, "hosts", len(hosts), "loader peak MB", peak_mb(), flush=True)

        def tasks():
            for box, excl in cell_patches(ctx):
                name = "%s_p%02d_%02d" % (cell, box[0], box[1])
                if name in dn:
                    continue
                disk_guard()
                yield patch_task(ctx, box, hosts, name,
                                 meta=dict(cell=cell, split=sp, patch=[box[0], box[1]], lens_excluded=excl))
        run_pool(tasks(), out, dn)
        del tasks, ctx
        gc.collect()


def inj_candidates(ctx, cell):
    import inject_v2 as I2
    idx, _ = I2.matched_hosts(ctx)
    lab2box = {}
    excl_boxes = {(b[0], b[1]): e for b, e in cell_patches(ctx)}
    out = []
    cat = ctx.cat
    for i in idx:
        x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
        box = (int(x // S.CORE), int(y // S.CORE))
        if excl_boxes.get(box, True):
            continue
        out.append((int(cat["label"][i]), x, y, box))
    return out


def arc_sn(ctx, x, y, stamps):
    """Matched-filter S/N of the noiseless injected arc: sqrt(sum_b sum_pix inj^2 / (f_b (s_b err_b)^2))."""
    import v2core as V
    tot = 0.0
    per = {}
    for b in B.BANDS:
        e, _ = ctx.cell.cutout(ctx.cell.err[b], x, y, V.HALF)
        sg = e.astype(np.float64) * ctx.noise[b]["s"]
        ok = np.isfinite(sg) & (sg > 0)
        v = float((stamps[b][ok] ** 2 / sg[ok] ** 2).sum() / ctx.noise[b]["f"])
        per[b] = float(np.sqrt(v))
        tot += v
    return float(np.sqrt(tot)), per


def cmd_inject(a):
    import inject_v2 as I2
    import inject_v3 as I3
    import v2core as V
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / "t2_plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
    else:
        cands = {}
        for cell in S.HELD_CELLS:
            ctx = load_ctx(cell)
            cands[cell] = inj_candidates(ctx, cell)
            print(cell, "injection hosts", len(cands[cell]), flush=True)
            del ctx
        injs, runs = S.injection_plan(cands)
        plan = dict(seed=S.SEED, n_candidates={c: len(v) for c, v in cands.items()}, injections=injs, runs=runs)
        plan_path.write_text(json.dumps(plan, indent=0))
        print("plan: %d injections in %d patch runs" % (len(injs), len(runs)), flush=True)
    if a.plan_only:
        return
    out = OUT / a.out
    dn = done(out)
    injs = {i["id"]: i for i in plan["injections"]}
    for cell in S.HELD_CELLS:
        runs = [r for r in plan["runs"] if r["cell"] == cell]
        if all(("inj_run%04d" % r["run"]) in dn for r in runs):
            continue
        ctx = load_ctx(cell)
        psfs, partner = I2.partner_psf(ctx, str(CACHE))
        lab2i = {int(l): i for i, l in enumerate(ctx.cat["label"])}
        hosts_all = [("%s_%d" % (cell, l), x, y) for l, x, y in cell_hosts(ctx)]

        def tasks():
            for r in runs:
                name = "inj_run%04d" % r["run"]
                if name in dn:
                    continue
                disk_guard()
                box = [b for b in S.patch_grid(ctx.cell.shape) if [b[0], b[1]] == list(r["patch"])][0]
                t = patch_task(ctx, box, [], name)
                ny, nx = t["valid"].shape
                inject = {b: np.zeros((ny, nx)) for b in B.BANDS}
                hosts, meta = [], []
                for iid in r["inj_ids"]:
                    inj = injs[iid]
                    rng = np.random.default_rng(inj["seed"])
                    te = inj["theta_e"] if inj["set"] == "sim" else I3.draw_theta_real(rng)
                    stamps, p, (x, y) = I3.injection_for_host(ctx, lab2i[inj["label"]], te, rng, psfs)
                    xi, yi = int(round(x)), int(round(y))
                    h = V.HALF
                    ys0, xs0 = yi - h - t["y0"], xi - h - t["x0"]
                    for b in B.BANDS:
                        st = stamps[b]
                        a0, a1 = max(0, ys0), min(ny, ys0 + st.shape[0])
                        c0, c1 = max(0, xs0), min(nx, xs0 + st.shape[1])
                        inject[b][a0:a1, c0:c1] += st[a0 - ys0:a1 - ys0, c0 - xs0:c1 - xs0]
                    sn, per = arc_sn(ctx, x, y, stamps)
                    hosts.append(("inj%04d" % iid, x, y))
                    meta.append(dict(id=iid, cell=cell, label=inj["label"], set=inj["set"], theta_e=te,
                                     mag_f146=p["mag_f146"], arc_sn=sn, arc_sn_bands=per, psf_partner=partner,
                                     params={k: v for k, v in p.items() if k not in ("sed",)}))
                t["hosts"] = hosts
                t["inject"] = inject
                t["meta"] = dict(cell=cell, patch=r["patch"], injections=meta)
                yield t
        run_pool(tasks(), out, dn)
        del tasks, ctx
        gc.collect()


def npz_patch(path, psf_fwhm, name, hx, hy, use_err=False):
    import v2core as V
    z = np.load(path, allow_pickle=False)
    n0 = z["stack"].shape[0]
    img, err = {}, {}
    yy, xx = np.mgrid[0:n0, 0:n0]
    far = np.hypot(xx - n0 // 2, yy - n0 // 2) * B.PIX > 3.5
    for b in list(B.BANDS) + ["stack"]:
        img[b] = z[b].astype(np.float64)
        if use_err and ("err_" + b) in z.files:
            err[b] = z["err_" + b].astype(np.float64) * 0.45     # NOISE_DEFAULT s of v2 rescore (UNVERIFIED)
        else:
            v = img[b][far & np.isfinite(img[b])]
            sig = 1.4826 * np.median(np.abs(v - np.median(v)))
            err[b] = np.full(img[b].shape, sig)
    if use_err and "stack" not in [k[4:] for k in z.files if k.startswith("err_")]:
        v = img["stack"][far & np.isfinite(img["stack"])]
        err["stack"] = np.full(img["stack"].shape, 1.4826 * np.median(np.abs(v - np.median(v))))
    psfs = {b: V.gauss_psf(float(psf_fwhm.get(b) or FWHM_DEFAULT[b])) for b in FWHM_DEFAULT}
    noise = {b: dict(NOISE_DEFAULT) for b in FWHM_DEFAULT}
    valid = np.ones(img["stack"].shape, bool)
    for b in img:
        valid &= np.isfinite(img[b])
    return dict(name=name, img=img, err=err, valid=valid, psfs=psfs, noise=noise, x0=0, y0=0,
                hosts=[(name, hx, hy)], inject=None)


def cmd_cohort(a):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / a.out
    dn = done(out)
    psf, hostxy = {}, {}
    for f in glob.glob(str(COHORT / "search-*.json")):
        j = json.loads(Path(f).read_text())
        c = j["summary"]["cell"]
        psf[c] = {b: (v or {}).get("fwhm_as") for b, v in (j["summary"].get("psf") or {}).items()}
        for h in j.get("hosts", []):
            hostxy[(c, int(h["label"]))] = (float(h["x"]), float(h["y"]))

    def tasks():
        for p in sorted(glob.glob(str(COHORT / "review" / "*" / "*.npz"))):
            name = Path(p).stem
            cell, lab = name.rsplit("_", 1)
            z = np.load(p, allow_pickle=False)
            if "stack" not in z.files:
                print("skip empty NPZ", name, flush=True)
                continue
            n0 = z["stack"].shape[0]
            x, y = hostxy.get((cell, int(lab)), (0.0, 0.0))
            hx, hy = n0 // 2 + (x - round(x)), n0 // 2 + (y - round(y))
            t = npz_patch(p, psf.get(cell, {}), name, hx, hy)
            t["meta"] = dict(cell=cell, label=int(lab), source="mac1_cutouts/review", psf="Gaussian at the cell's recorded FWHM")
            yield t
        # cross-check only (not the T3 number): the 439 px ECLIPSE cutout of L011565 with its err arrays
        z = np.load(ECL_L011565, allow_pickle=False)
        n0 = z["stack"].shape[0]
        x, y = hostxy.get(("054m53x59y62", 46), (0.0, 0.0))
        t = npz_patch(ECL_L011565, psf.get("054m53x59y62", {}), "L011565_e439_crosscheck",
                      n0 // 2 + (x - round(x)), n0 // 2 + (y - round(y)), use_err=True)
        t["meta"] = dict(cell="054m53x59y62", label=46, source="v3work/ecl_cutouts e439", crosscheck=True)
        yield t
    run_pool(tasks(), out, dn)


def main():
    below_normal()
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd")
    s = sp.add_parser("smoke")
    s.add_argument("--cell", required=True)
    s.add_argument("--patch", type=int, nargs=2, required=True)
    s = sp.add_parser("nulls")
    s.add_argument("--cells", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s = sp.add_parser("inject")
    s.add_argument("--out", default="t2_injections.jsonl")
    s.add_argument("--plan-only", action="store_true")
    s = sp.add_parser("cohort")
    s.add_argument("--out", default="t3_cohort.jsonl")
    a = ap.parse_args()
    print("start", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "free %.1f GB" % disk_guard(),
          "params sha256", B.params_sha256(), flush=True)
    {"smoke": cmd_smoke, "nulls": cmd_nulls, "inject": cmd_inject, "cohort": cmd_cohort}[a.cmd](a)
    print("end", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "loader peak MB", peak_mb(), flush=True)


if __name__ == "__main__":
    main()
