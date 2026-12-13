"""B1 seeded split and injection plan (written before any B1 run; PREDECLARATION_B1_B2.md section B1).

Cells (fixed by the predeclaration):
  calibration  054m53x60y62, 054m53x61y61, 054m53x62y57
  held-out     054m53x61y65, 054m53x62y63, 054m53x63y57, 054m53x63y64
Patches: every 512 x 512 core tile of each cell (fixed grid from pixel 0). A patch is excluded from the nulls if any
catalogued lens (inventory/known-lenses.json: ECLIPSE all grades + SIMBAD lens types) lies within 10" of its core.
Hosts: cell.select_hosts (the v1 host list: is_extended, F146 kron AB 15-22) whose centre is in the patch core; a
host is an 'edge' host (excluded from the null counts) if < 90% of its 0-3" disc is valid in all bands.
Injection plan (T2): seeded (SEED) draws over held-out hosts chosen by the existing injector's own host selection
(inject_v2.matched_hosts: red massive-elliptical-like, F146 18.5-21, >= 8" from ECLIPSE, edge-safe), excluding hosts
in null-excluded patches. Simulation set: N_PER_THETA per theta_E in THETA_SIM (0.5-2.5"); real-like set: N_REAL
with the v3 real-like theta_E draw. Source magnitudes, SED, lens and source parameters: inject_v3.draw (F146 21.5-25).
Hosts injected in the same patch run are >= MIN_SEP_AS apart and unique within the run.
"""
import numpy as np

CAL_CELLS = ("054m53x60y62", "054m53x61y61", "054m53x62y57")
HELD_CELLS = ("054m53x61y65", "054m53x62y63", "054m53x63y57", "054m53x63y64")
SEED = 20261212
CORE = 512
LENS_EXCL_AS = 10.0
EDGE_FRAC = 0.9
THETA_SIM = (0.5, 0.8, 1.2, 1.8, 2.5)
N_PER_THETA = 50          # 250 simulation injections
N_REAL = 100              # real-like (v3 measure), reported separately
MIN_SEP_AS = 15.0
PIX = 0.0549835


def split_of(cell):
    if cell in CAL_CELLS:
        return "calibration"
    if cell in HELD_CELLS:
        return "heldout"
    return None


def patch_grid(shape, core=CORE):
    ny, nx = shape
    out = []
    for iy in range(int(np.ceil(ny / core))):
        for ix in range(int(np.ceil(nx / core))):
            out.append((ix, iy, ix * core, min((ix + 1) * core, nx), iy * core, min((iy + 1) * core, ny)))
    return out


def lens_excluded(core_box, lens_px):
    """core_box (x0, x1, y0, y1) cell px; lens_px list of (x, y). True if a lens is within 10" of the core."""
    x0, x1, y0, y1 = core_box
    r = LENS_EXCL_AS / PIX
    for x, y in lens_px:
        dx = max(x0 - x, 0, x - (x1 - 1))
        dy = max(y0 - y, 0, y - (y1 - 1))
        if np.hypot(dx, dy) <= r:
            return True
    return False


def injection_plan(cands):
    """cands: dict cell -> list of (label, x, y, patch_id) eligible held-out hosts (matched_hosts, not excluded).
    Returns list of injections {id, cell, label, x, y, patch, set, theta_e, seed} and list of runs
    {run, cell, patch, inj_ids}. Deterministic in SEED."""
    rng = np.random.default_rng(SEED)
    jobs = []
    for te in THETA_SIM:
        jobs += [("sim", te)] * N_PER_THETA
    jobs += [("real", None)] * N_REAL
    pool = [(c, h) for c in HELD_CELLS for h in cands.get(c, [])]
    order = rng.permutation(len(pool))
    injs = []
    k = 0
    for j, (kind, te) in enumerate(jobs):
        c, h = pool[order[k % len(pool)]]
        k += 1
        if k % len(pool) == 0:
            order = rng.permutation(len(pool))
        injs.append(dict(id=j, cell=c, label=int(h[0]), x=float(h[1]), y=float(h[2]), patch=list(h[3]), set=kind,
                         theta_e=te, seed=int(rng.integers(0, 2 ** 31 - 1))))
    # group into patch runs: greedy, hosts unique and >= MIN_SEP_AS apart within a run
    runs = []
    for inj in injs:
        placed = False
        for r in runs:
            if r["cell"] != inj["cell"] or r["patch"] != inj["patch"]:
                continue
            ok = all(o["label"] != inj["label"] and np.hypot(o["x"] - inj["x"], o["y"] - inj["y"]) * PIX >= MIN_SEP_AS
                     for o in r["_m"])
            if ok:
                r["_m"].append(inj)
                placed = True
                break
        if not placed:
            runs.append(dict(cell=inj["cell"], patch=inj["patch"], _m=[inj]))
    out_runs = []
    for i, r in enumerate(runs):
        out_runs.append(dict(run=i, cell=r["cell"], patch=r["patch"], inj_ids=[o["id"] for o in r["_m"]]))
    return injs, out_runs
