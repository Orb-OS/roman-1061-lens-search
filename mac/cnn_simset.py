"""Stamp sets for the Roman lens-finding CNN job (mac/roman_cnn_train_job.sh), built on the Windows laptop (instructed by Ops).

Every stamp is 128 x 128 px (7.04") with 10 channels: the 5 raw bands (f062, f106, f146, f158, f213; MJy/sr) and the
same 5 bands after the v1 host model (lenscore.host_model, the harmonic isophote fit v1 uses) is subtracted. Inputs
are never host-subtracted only (research addition N1). Stored float16, in NPZ shards that hold plain arrays only
(no object arrays), so the job reads them with np.load(..., allow_pickle=False). Nothing here uses pickle.

Kinds of shard
  train / val  simulated set for pre-training: class 2 (lens) = a real host stamp from a local coadd with an injected
               arc; class 0 (normal) = a real host stamp, nothing added. Positives are injected FIRST and the v1 host
               model is fitted AFTER, so the subtracted channels carry real subtraction errors (research addition N1).
  hardneg      class 1 (arc-like contaminant): every v1 flag from the Windows laptop search_* outputs and the Apple M2 Max Mac batches, from
               their NPZ review cutouts, minus test cells and anything within 5" of an ECLIPSE object.
  eclipse      the ECLIPSE lenses with a stamp: evaluation only, never trained on (class -1).
  field        every v2 host (is_extended, F146 kron <= 23) of the local-coadd cells, for scoring (class -1).

Injections (positives)
  lens:   SIE (+ external shear) aligned with the host light, inject_v2.draw_params via inject_v3.draw;
  theta_E: inject_v3.draw_theta_real: log-normal, median 0.85", sigma_ln 0.4, truncated to 0.3-2.5" (research addition
          N8; includes theta_E < 0.8");
  source: elliptical Sersic, n uniform 0.5-2.0 (range UNVERIFIED), plus 0-3 clumps (inject_v2), SED from the measured
          L003345 arc with a power-law tilt (inject_v3.draw); lensed F146 AB uniform 21.5-25.0 (inject_v2.MAG_RANGE);
  PSF:    the REAL empirical per-band PSF of a different cell (v2work/ctx_<cell>.npz cache, psf_054m53x61y64.npz),
          never a Gaussian; train and val draw from disjoint PSF pools;
  hosts:  real hosts in the top 25% of the frozen v3 lens-host prior (v3/hostprior.py score, v3work/prior_frozen.json),
          the population v3 scans, at least 8" from any ECLIPSE object (as inject_v3).
Negatives (class 0): half from the same top-25% prior population (so the prior is not a shortcut), half from all v2
hosts of the same cells. Each stamp's host centre is shifted by a uniform integer -5..5 px in x and y.

Cells: the frozen test cells (61y59, 61y61, 62y57, 63y58) are never used for train/val/hardneg; they appear only in the
field (scoring) set. Validation holds out whole cells (VAL_CELLS) for both hosts and PSFs.

Since 11 Dec (Ops): nothing is rendered here. `export` writes the job's small pinned inputs (host cutouts as raw
bands, the drawn source parameters, the empirical PSFs, the real hard-negative and ECLIPSE cutouts) and a few reference
stamps rendered from exactly those bytes with mac/cnn_render.py, the renderer the Apple M2 Max Mac stage runs. A free-space guard
refuses any write that would leave the drive under --min-free-gb (default 20, lead 11 Dec: max-use returns keep their own 15 GB stop) free; nothing is written twice.

  python cnn_simset.py plan     --scratch DIR --out PLAN.json [--n-train N --n-val N]
  python cnn_simset.py export   --scratch DIR --plan PLAN.json --out DIR [--min-free-gb 20] [--pilot N]
  python cnn_simset.py manifest --inputs DIR --out mac/CNN-TRAIN-DATA.json
numpy + scipy (+ asdf/pyarrow through cell.py) only. One process; BLAS threads are set to 1 below.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                      # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for _p in (EXP / "v3", EXP / "v2", EXP, EXP / "review_records" / "phys"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cnn_render as R               # noqa: E402  (the pinned renderer, shared with the Apple M2 Max Mac stage)

VERSION = "cnn-simset-2"
STAMP = 128
HALF = STAMP // 2
CHANNELS = 10
BANDS = ("f062", "f106", "f146", "f158", "f213")
PIX = 0.0549835                          # arcsec / px (cell.PIX, checked by cell.Cell at load)
RMAX_PX = 4.0 / PIX                      # v1 host-model radius (cell.RMAX_MODEL_AS)
SHIFT_PX = 5
SEED = 20261212
SHARD_N = 1024                           # stamps per shard
TEST_CELLS = ("054m53x61y59", "054m53x61y61", "054m53x62y57", "054m53x63y58")
VAL_CELLS = ("054m53x61y55", "054m53x62y63")
# Training cells whose hosts carry v3 prior features (prior_field.jsonl): injection hosts and half the negatives.
PRIOR_TRAIN_CELLS = ("054m53x57y64", "054m53x57y66", "054m53x59y66", "054m53x60y62", "054m53x61y65", "054m53x63y64")
# Training cells with local coadds but no prior features: negatives only (all v2 hosts).
PLAIN_TRAIN_CELLS = ("054m53x56y63", "054m53x58y60", "054m53x59y61", "054m53x59y63", "054m53x63y57")
DATA_DIRS = ("data", "data_mac1", "data_mac2")
# Empirical PSF sets (never Gaussian; ctx_056m53x56y63 and 58y60 are Gaussian fall-backs and are excluded).
PSF_TRAIN_POOL = ("054m53x57y64", "054m53x57y66", "054m53x59y61", "054m53x59y63", "054m53x59y66", "054m53x60y62",
                  "054m53x61y64", "054m53x61y65", "054m53x63y57", "054m53x63y64")
PSF_VAL_POOL = VAL_CELLS
ECL_EXCLUDE_SIM_AS = 8.0                 # inject_v3: hosts >= 8" from any ECLIPSE object
ECL_EXCLUDE_HARDNEG_AS = 5.0             # brief: hard negatives minus anything within 5" of an ECLIPSE lens
PRIOR_TOP_FRACTION = 0.25
N_SRC_RANGE = (0.5, 2.0)                 # Sersic index of the source (UNVERIFIED range)
SEARCH_DIRS = ("search", "search_63y61", "search_b4", "search_v1", "search_mac1_refused", "search_mac2_refused",
               "search_mac3_refused", "mac1_cutouts", "mac2_cutouts", "mac3_cutouts", "mac4_cutouts")
CLASS_NORMAL, CLASS_CONTAM, CLASS_LENS, CLASS_UNKNOWN = 0, 1, 2, -1


# ----------------------------------------------------------------------------- stamp processing (shared with scoring)
def cut128(arr, x, y, dx=0, dy=0):
    """128-px window whose host centroid sits at about (64 - dx, 64 - dy); None if it leaves the array."""
    xi, yi = int(round(float(x))) + dx, int(round(float(y))) + dy
    x0, y0 = xi - HALF, yi - HALF
    ny, nx = arr.shape
    if x0 < 0 or y0 < 0 or x0 + STAMP > nx or y0 + STAMP > ny:
        return None, None
    return np.asarray(arr[y0:y0 + STAMP, x0:x0 + STAMP], np.float64), (float(x) - x0, float(y) - y0)


def valid_fraction(raw):
    return float(np.isfinite(raw).mean())


# ----------------------------------------------------------------------------- injection
def load_psf(scratch, cell):
    p = Path(scratch) / "v2work" / (("psf_%s.npz" if cell == "054m53x61y64" else "ctx_%s.npz") % cell)
    meta = json.loads(p.with_suffix(".json").read_text())
    info = meta.get("psf_info", meta)
    for b in BANDS:
        if not str(info[b]["kind"]).startswith("empirical"):
            raise ValueError("non-empirical PSF %s %s" % (cell, b))
    z = np.load(p, allow_pickle=False)
    return {b: np.asarray(z[b], np.float64) for b in BANDS}


def draw_injection(rng, host_q, host_phi):
    import inject_v3 as I3
    theta = I3.draw_theta_real(rng)
    p = I3.draw(rng, theta, host_q, host_phi)
    p["n_src"] = float(rng.uniform(*N_SRC_RANGE))
    return p


# ----------------------------------------------------------------------------- catalogues and the plan
def data_dir_for(scratch, cell):
    for d in DATA_DIRS:
        if len(glob.glob(str(Path(scratch) / d / ("r01061_p_v*_%s_*_coadd.asdf" % cell)))) == 5:
            return Path(scratch) / d
    return None


def eclipse_positions():
    rows = json.loads((EXP / "inventory" / "eclipse-in-footprint.json").read_text())
    return [(float(r["RA_obj"]), float(r["DEC_obj"]), r["Unique_Identifier"], r["Expert_Grade"]) for r in rows]


def sep_as(ra1, dec1, ra2, dec2):
    """Small-angle separation in arcsec (arrays allowed)."""
    d = np.radians(dec2)
    dx = (np.asarray(ra1) - ra2) * np.cos(d)
    return np.hypot(dx, np.asarray(dec1) - dec2) * 3600.0


def near_eclipse(ra, dec, radius_as):
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    out = np.zeros(ra.shape, bool)
    for era, edec, _, _ in eclipse_positions():
        out |= sep_as(ra, dec, era, edec) < radius_as
    return out


def v2_hosts(scratch, cell):
    """v2 host list of a local cell (is_extended, finite F146 kron <= 23): label, x, y, ra, dec, mag, q, phi."""
    import cell as C
    import eclipse_hosts as EH
    d = data_dir_for(scratch, cell)
    _, catfile = C.find_files(d, cell)
    cat = C.load_catalogue(catfile)
    idx = EH.select_hosts_v2(cat)
    ok = np.isfinite(cat["x_centroid"][idx]) & np.isfinite(cat["y_centroid"][idx])
    idx = idx[ok]
    e = cat["ellipticity"][idx]
    o = cat["orientation_pix"][idx]
    return [dict(cell=cell, label=int(cat["label"][i]), x=float(cat["x_centroid"][i]), y=float(cat["y_centroid"][i]),
                 ra=float(cat["ra"][i]), dec=float(cat["dec"][i]), mag=float(cat["kron_abmag"][i]),
                 q=float(1.0 - e[j]) if np.isfinite(e[j]) else 0.8,
                 phi=float(np.radians(o[j])) if np.isfinite(o[j]) else 0.0) for j, i in enumerate(idx)]


def prior_top(scratch, cells):
    """(cell, label) of hosts in the top PRIOR_TOP_FRACTION of the frozen v3 prior (w_mc), per the frozen field
    standardiser; ranked over the pooled frozen field scores, as hostprior.percentile_in."""
    import hostprior as HP
    frozen = json.loads((Path(scratch) / "v3work" / "prior_frozen.json").read_text())
    st = {k: tuple(v) for k, v in frozen["standardiser"].items()}
    w = tuple(frozen["weights"])
    field = np.asarray(frozen["field_scores_sorted"], float)
    cut = np.quantile(field, 1.0 - PRIOR_TOP_FRACTION)
    rows = [json.loads(l) for l in (Path(scratch) / "v3work" / "prior_field.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["cell"] in cells]
    s = HP.score(HP.arrays(rows), st, w)
    return {(r["cell"], r["label"]): float(v) for r, v in zip(rows, s) if v >= cut}, float(cut), frozen["chosen"]


def flag_rows(scratch):
    """Every v1 flag (passes_v1) in the Windows laptop search outputs and Apple M2 Max Mac batches, deduplicated, with its NPZ path."""
    flags, npz = {}, {}
    for d in SEARCH_DIRS:
        for f in sorted(glob.glob(str(Path(scratch) / d / "search-*.json"))):
            rec = json.loads(Path(f).read_text())
            cell = rec["summary"]["cell"]
            for h in rec.get("hosts", []):
                if h.get("passes_v1") and h.get("x") is not None:
                    flags.setdefault((cell, int(h["label"])), dict(cell=cell, label=int(h["label"]), x=float(h["x"]),
                                                                   y=float(h["y"]), ra=float(h["ra"]),
                                                                   dec=float(h["dec"])))
        for f in sorted(glob.glob(str(Path(scratch) / d / "review" / "*" / "*.npz"))):
            stem = Path(f).stem
            cell, _, label = stem.rpartition("_")
            if label.isdigit():
                npz.setdefault((cell, int(label)), f)
    return flags, npz


def plan(scratch, n_train, n_val, seed=SEED):
    rng = np.random.default_rng(seed)
    out = dict(version=VERSION, seed=seed, stamp=STAMP, channels=CHANNELS, shard_n=SHARD_N, test_cells=TEST_CELLS,
               val_cells=VAL_CELLS, prior_train_cells=PRIOR_TRAIN_CELLS, plain_train_cells=PLAIN_TRAIN_CELLS,
               psf_train_pool=PSF_TRAIN_POOL, psf_val_pool=PSF_VAL_POOL, stamps=[])
    top, cut, chosen = prior_top(scratch, set(PRIOR_TRAIN_CELLS) | set(VAL_CELLS))
    out["prior"] = dict(chosen=chosen, top_fraction=PRIOR_TOP_FRACTION, score_cut=cut, n_top=len(top))
    hosts = {}
    for cell in PRIOR_TRAIN_CELLS + PLAIN_TRAIN_CELLS + VAL_CELLS:
        hs = v2_hosts(scratch, cell)
        bad = near_eclipse([h["ra"] for h in hs], [h["dec"] for h in hs], ECL_EXCLUDE_SIM_AS)
        hosts[cell] = [h for h, b in zip(hs, bad) if not b]
    stamps = out["stamps"]

    def add(kind, cls, h, extra=None):
        stamps.append(dict(kind=kind, cls=cls, cell=h["cell"], label=h["label"], x=h["x"], y=h["y"], q=h["q"],
                           phi=h["phi"], dx=int(rng.integers(-SHIFT_PX, SHIFT_PX + 1)),
                           dy=int(rng.integers(-SHIFT_PX, SHIFT_PX + 1)), seed=int(rng.integers(0, 2 ** 62)),
                           prior=top.get((h["cell"], h["label"])), **(extra or {})))

    for kind, n, prior_cells, plain_cells, pool in (
            ("train", n_train, PRIOR_TRAIN_CELLS, PLAIN_TRAIN_CELLS, PSF_TRAIN_POOL),
            ("val", n_val, VAL_CELLS, (), PSF_VAL_POOL)):
        tops = [h for c in prior_cells for h in hosts[c] if (c, h["label"]) in top]
        alls = [h for c in prior_cells + plain_cells for h in hosts[c]]
        npos = n // 2
        for _ in range(npos):
            h = tops[int(rng.integers(len(tops)))]
            partners = [c for c in pool if c != h["cell"]]
            add(kind, CLASS_LENS, h, dict(psf=partners[int(rng.integers(len(partners)))]))
        for j in range(n - npos):
            src = tops if j % 2 == 0 else alls
            add(kind, CLASS_NORMAL, src[int(rng.integers(len(src)))])
    flags, npz = flag_rows(scratch)
    out["flags_found"] = len(flags)
    kept = []
    for key in sorted(flags):
        f = flags[key]
        if f["cell"] in TEST_CELLS or key not in npz:
            continue
        if near_eclipse([f["ra"]], [f["dec"]], ECL_EXCLUDE_HARDNEG_AS)[0]:
            continue
        kept.append(dict(f, kind="hardneg", cls=CLASS_CONTAM, npz=os.path.relpath(npz[key], scratch), dx=0, dy=0))
    out["hardneg_excluded"] = dict(test_cells=sum(1 for k in flags if k[0] in TEST_CELLS),
                                   no_npz=sum(1 for k in flags if k not in npz and k[0] not in TEST_CELLS))
    stamps.extend(kept)
    plan_ecl = json.loads((Path(scratch) / "v3work" / "ecl_cutouts" / "plan.json").read_text())
    for era, edec, uid, grade in eclipse_positions():
        hit = [p for p in plan_ecl if p["uid"] == uid]
        files = glob.glob(str(Path(scratch) / "v3work" / "ecl_cutouts" / ("%s_*.npz" % uid.split("-")[-1])))
        if hit and files:
            p = hit[0]
            stamps.append(dict(kind="eclipse", cls=CLASS_UNKNOWN, cell=p["cell"], label=int(p["label"]), x=p["x"],
                               y=p["y"], npz=os.path.relpath(files[0], scratch), half=int(p["half"]), uid=uid,
                               grade=grade, ra=era, dec=edec, dx=0, dy=0))
            continue
        stamps.append(dict(kind="eclipse", cls=CLASS_UNKNOWN, uid=uid, grade=grade, ra=era, dec=edec, dx=0, dy=0,
                           cell=None))
    for cell in sorted(set(PRIOR_TRAIN_CELLS + PLAIN_TRAIN_CELLS + VAL_CELLS + TEST_CELLS)):
        for h in v2_hosts(scratch, cell):
            stamps.append(dict(kind="field", cls=CLASS_UNKNOWN, cell=cell, label=h["label"], x=h["x"], y=h["y"],
                               ra=h["ra"], dec=h["dec"], dx=0, dy=0))
    # shard assignment: each kind's stamps in a seeded random order, SHARD_N per shard
    for kind in ("train", "val", "hardneg", "eclipse", "field"):
        idx = [i for i, s in enumerate(stamps) if s["kind"] == kind]
        order = rng.permutation(len(idx)) if kind in ("train", "val") else np.arange(len(idx))
        for slot, j in enumerate(order):
            stamps[idx[j]]["shard"] = "%s-%03d" % (kind, slot // SHARD_N)
            stamps[idx[j]]["slot"] = slot % SHARD_N
    for i, s in enumerate(stamps):
        s["id"] = i
    return out


# ----------------------------------------------------------------------------- rendering
def eclipse_from_coadd(s, hosts_by_cell):
    """An ECLIPSE object with no cutout: the nearest v2 host within 1" in a local cell, if any."""
    best = None
    for cell, hs in hosts_by_cell.items():
        for h in hs:
            d = float(sep_as(h["ra"], h["dec"], s["ra"], s["dec"]))
            if d < 1.0 and (best is None or d < best[0]):
                best = (d, h)
    return None if best is None else best[1]


# ----------------------------------------------------------------------------- the free-space guard
class SpaceStop(Exception):
    pass


class SpaceGuard:
    """Refuses any write that would leave the output drive with less than min_free_gb free (lead, 11 Dec: Windows laptop disk
    budget). check(n) runs before every file write; a refusal stops the export cleanly with nothing half-written."""

    def __init__(self, folder, min_free_gb):
        self.folder, self.floor = Path(folder), float(min_free_gb) * 1e9

    def free(self):
        return shutil.disk_usage(self.folder).free

    def check(self, nbytes, what):
        free = self.free()
        if free - nbytes < self.floor:
            raise SpaceStop("%s: %.2f GB free, writing %.2f GB would go below the %.1f GB floor"
                            % (what, free / 1e9, nbytes / 1e9, self.floor / 1e9))
        return free


def save_npz(guard, path, arrays, record):
    """Write one NPZ of plain arrays (checked first by the guard), atomically; record name, bytes and sha256."""
    est = sum(np.asarray(a).nbytes for a in arrays.values()) + 4096 * len(arrays)
    guard.check(est, path.name)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)
    raw = path.read_bytes()
    record[path.name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    print("wrote", path.name, len(raw), flush=True)


# ----------------------------------------------------------------------------- export of the pinned inputs
REAL_KINDS = {"hardneg": 1, "eclipse": 3}
SPLITS = {"train": 0, "val": 1, "field": 2}


def host_cutout(img, x, y):
    """(HOST, HOST) cutout centred on the rounded centroid; outside the array -> NaN."""
    H = R.HOST // 2
    xi, yi = int(round(x)), int(round(y))
    out = np.full((R.HOST, R.HOST), np.nan, np.float32)
    ny, nx = img.shape
    x0, y0 = xi - H, yi - H
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(nx, x0 + R.HOST), min(ny, y0 + R.HOST)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def real_raw(scratch, s, hosts_by_cell, host_imgs):
    """(raw (5,128,128) float32, cx, cy, extra) for a hard negative or an ECLIPSE lens, or None."""
    if s.get("npz"):
        z = np.load(Path(scratch) / s["npz"], allow_pickle=False)
        if not all(b in z.files for b in BANDS):
            return None  # empty or partial cutout NPZ (no band planes): skipped like an off-edge stamp
        half = s.get("half") or (z["f146"].shape[0] - 1) // 2
        xi, yi = int(round(s["x"])), int(round(s["y"]))
        x_in, y_in = s["x"] - xi + half, s["y"] - yi + half
        raw = []
        for b in BANDS:
            c, cen = cut128(z[b], x_in, y_in)
            if c is None:
                return None
            raw.append(c)
        return np.stack(raw).astype(np.float32), cen[0], cen[1], {}
    h = eclipse_from_coadd(s, hosts_by_cell)
    if h is None or (h["cell"], h["label"]) not in host_imgs:
        return None
    host, fx, fy = host_imgs[(h["cell"], h["label"])]
    return R.crop(host, 0, 0).astype(np.float32), R.HALF + fx, R.HALF + fy, dict(cell=h["cell"], label=h["label"])


def export(scratch, plan_path, out, min_free_gb, pilot=0):
    """The job's pinned inputs (no rendered sims): host cutouts (raw bands), the drawn source-parameter population,
    the empirical PSFs, the real hard-negative and ECLIPSE cutouts, and reference stamps rendered here with cnn_render
    from exactly these bytes (the Apple M2 Max Mac's drift check). pilot > 0 keeps the first `pilot` stamps of each kind."""
    import cell as C
    P = json.loads(Path(plan_path).read_text())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    guard = SpaceGuard(out, min_free_gb)
    guard.check(0, "start")
    stamps = P["stamps"]
    if pilot:
        keep, seen = [], {}
        for s in stamps:
            k = (s["kind"], s.get("cls"))
            if seen.get(k, 0) < pilot:
                seen[k] = seen.get(k, 0) + 1
                keep.append(s)
        stamps = keep
    field = [s for s in stamps if s["kind"] == "field"]
    sims = [s for s in stamps if s["kind"] in ("train", "val")]
    radec = {(s["cell"], s["label"]): (s["ra"], s["dec"]) for s in field}
    pos = {}
    for s in field + sims:
        pos.setdefault((s["cell"], s["label"]), (s["x"], s["y"]))
    keys = sorted(pos)
    psf_cells = list(PSF_TRAIN_POOL) + [c for c in PSF_VAL_POOL if c not in PSF_TRAIN_POOL]
    psfs = np.stack([np.stack([load_psf(scratch, c)[b] for b in BANDS]) for c in psf_cells])
    record = {}
    save_npz(guard, out / "cnn-psfs.npz", dict(psf=psfs, cells=np.array(psf_cells, "<U12")), record)
    # host cutouts: one float16 .npy (N, 5, HOST, HOST), filled in place one cell at a time (written once; the Apple M2 Max Mac
    # stage memory-maps it, so parallel render workers share one copy), and their metadata in an NPZ
    nbytes = len(keys) * 5 * R.HOST * R.HOST * 2
    guard.check(nbytes, "cnn-hosts.npy")
    tmp = out / "cnn-hosts.npy.partial"
    mm = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.float16, shape=(len(keys), 5, R.HOST, R.HOST))
    slots, hid = {}, {}
    meta = dict(fx=[], fy=[], cell=[], label=[], ra=[], dec=[])
    t0 = time.time()
    for cell in sorted({k[0] for k in keys}):
        cl = C.Cell(data_dir_for(scratch, cell), cell)
        for key in [k for k in keys if k[0] == cell]:
            x, y = pos[key]
            h = len(hid)
            mm[h] = np.stack([host_cutout(cl.img[b], x, y) for b in BANDS]).astype(np.float16)
            fx, fy = float(x) - round(float(x)), float(y) - round(float(y))
            slots[key] = (h, fx, fy)
            hid[key] = h
            for k, v in (("fx", fx), ("fy", fy), ("cell", cell), ("label", key[1]),
                         ("ra", radec.get(key, (np.nan, np.nan))[0]), ("dec", radec.get(key, (np.nan, np.nan))[1])):
                meta[k].append(v)
        print("hosts of", cell, "done, %.0f s" % (time.time() - t0), flush=True)
        del cl
    mm.flush()
    del mm  # (Windows will not rename a file that is still mapped)
    os.replace(tmp, out / "cnn-hosts.npy")
    record["cnn-hosts.npy"] = dict(bytes=(out / "cnn-hosts.npy").stat().st_size, sha256=file_sha256(out / "cnn-hosts.npy"))
    hosts_mm = np.load(out / "cnn-hosts.npy", mmap_mode="r", allow_pickle=False)
    host_imgs = {k: (hosts_mm[h], fx, fy) for k, (h, fx, fy) in slots.items()}
    save_npz(guard, out / "cnn-hostmeta.npz", dict(
        fx=np.array(meta["fx"], np.float32), fy=np.array(meta["fy"], np.float32), cell=np.array(meta["cell"], "<U12"),
        label=np.array(meta["label"], np.int64), ra=np.array(meta["ra"], np.float64),
        dec=np.array(meta["dec"], np.float64)), record)
    # the population: every sim and field stamp as a row; lens rows carry their drawn source parameters
    rows, dropped = [], {}
    for s in sims + field:
        key = (s["cell"], s["label"])
        host, fx, fy = host_imgs[key]
        dx, dy = (s.get("dx", 0), s.get("dy", 0)) if s["kind"] != "field" else (0, 0)
        if R.valid_fraction(R.crop(host, dx, dy)) < R.MIN_VALID:
            dropped[s["kind"]] = dropped.get(s["kind"], 0) + 1
            continue
        par, clumps, psf = np.full(len(R.PAR), np.nan), np.zeros((R.MAX_CLUMPS, 4)), -1
        if s["cls"] == CLASS_LENS:
            p = draw_injection(np.random.default_rng(s["seed"]), s["q"], s["phi"])
            vals = dict(p, **{"sed_" + b: p["sed"][b] for b in BANDS})
            par = np.array([float(vals[k]) for k in R.PAR])
            for j, c in enumerate(p["clumps"]):
                clumps[j] = [c["dx"], c["dy"], c["sig"], c["frac"]]
            psf = psf_cells.index(s["psf"])
        rows.append(dict(s=s, hid=hid[key], dx=dx, dy=dy, par=par, clumps=clumps, psf=psf))
    nfield = 0
    for r in rows:
        if r["s"]["kind"] == "field":
            r["shard"], r["slot"] = nfield // SHARD_N, nfield % SHARD_N
            nfield += 1
        else:
            r["shard"], r["slot"] = int(r["s"]["shard"].split("-")[1]), int(r["s"]["slot"])
    pop = dict(id=np.array([r["s"]["id"] for r in rows], np.int64), hid=np.array([r["hid"] for r in rows], np.int64),
               split=np.array([SPLITS[r["s"]["kind"]] for r in rows], np.int8),
               y=np.array([r["s"]["cls"] for r in rows], np.int8),
               shard=np.array([r["shard"] for r in rows], np.int16), slot=np.array([r["slot"] for r in rows], np.int16),
               dx=np.array([r["dx"] for r in rows], np.int8), dy=np.array([r["dy"] for r in rows], np.int8),
               psf=np.array([r["psf"] for r in rows], np.int16), par=np.stack([r["par"] for r in rows]),
               clumps=np.stack([r["clumps"] for r in rows]),
               prior=np.array([np.nan if r["s"].get("prior") is None else r["s"]["prior"] for r in rows], np.float32))
    save_npz(guard, out / "cnn-population.npz", pop, record)
    # real cutouts: hard negatives and the ECLIPSE lenses (raw bands; the Apple M2 Max Mac computes the subtracted channels)
    hosts_by_cell = {}
    for s in field:
        hosts_by_cell.setdefault(s["cell"], []).append(dict(cell=s["cell"], label=s["label"], ra=s["ra"], dec=s["dec"]))
    real = []
    for s in [s for s in stamps if s["kind"] in REAL_KINDS]:
        got = real_raw(scratch, s, hosts_by_cell, host_imgs)
        if got is None or R.valid_fraction(got[0]) < R.MIN_VALID:
            dropped[s["kind"]] = dropped.get(s["kind"], 0) + 1
            continue
        raw, cx, cy, extra = got
        real.append(dict(s=dict(s, **extra), raw=raw, cx=cx, cy=cy))
    ra_ = lambda r: np.nan if r["s"].get("ra") is None else r["s"]["ra"]  # noqa: E731
    dec_ = lambda r: np.nan if r["s"].get("dec") is None else r["s"]["dec"]  # noqa: E731
    save_npz(guard, out / "cnn-real.npz", dict(
        raw=np.stack([r["raw"] for r in real]).astype(np.float16), cx=np.array([r["cx"] for r in real], np.float32),
        cy=np.array([r["cy"] for r in real], np.float32), y=np.array([r["s"]["cls"] for r in real], np.int8),
        set=np.array([REAL_KINDS[r["s"]["kind"]] for r in real], np.int8),
        cell=np.array([r["s"].get("cell") or "" for r in real], "<U12"),
        label=np.array([-1 if r["s"].get("label") is None else r["s"]["label"] for r in real], np.int64),
        uid=np.array([r["s"].get("uid", "") for r in real], "<U16"),
        ra=np.array([ra_(r) for r in real], np.float64), dec=np.array([dec_(r) for r in real], np.float64),
        id=np.array([r["s"]["id"] for r in real], np.int64)), record)
    # reference stamps, rendered here from the staged (float16) bytes: the Apple M2 Max Mac re-renders and compares
    ref = reference_stamps(out)
    save_npz(guard, out / "cnn-reference.npz", ref, record)
    body = dict(version=VERSION, render_version=R.VERSION, record=record, dropped=dropped, pilot=pilot,
                counts=dict(hosts=len(hid), rows=len(rows), field=nfield, real=len(real)),
                seconds=round(time.time() - t0))
    (out / "export.json").write_text(json.dumps(body, indent=1) + "\n")
    return body


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_inputs(folder):
    """The staged inputs as the Apple M2 Max Mac stage reads them: np.load(..., allow_pickle=False) only; the host cutouts are
    memory-mapped."""
    folder = Path(folder)
    H = dict(np.load(folder / "cnn-hostmeta.npz", allow_pickle=False))
    H["raw"] = np.load(folder / "cnn-hosts.npy", mmap_mode="r", allow_pickle=False)
    pop = dict(np.load(folder / "cnn-population.npz", allow_pickle=False))
    psf = np.load(folder / "cnn-psfs.npz", allow_pickle=False)["psf"]
    real = dict(np.load(folder / "cnn-real.npz", allow_pickle=False))
    return H, pop, psf, real


def reference_rows(pop, real):
    """Which stamps are reference stamps: the first two lens and two normal train rows, the first field row, the first
    hard negative and the first ECLIPSE stamp (as present)."""
    out = []
    for split, y, k in ((0, 2, 2), (0, 0, 2), (2, -1, 1)):
        idx = np.flatnonzero((pop["split"] == split) & (pop["y"] == y))[:k]
        out += [("pop", int(i)) for i in idx]
    for s in (1, 3):
        idx = np.flatnonzero(real["set"] == s)[:1]
        out += [("real", int(i)) for i in idx]
    return out


def render_row(kind, i, H, pop, psf, real):
    if kind == "real":
        return R.real_stamp(real["raw"][i], real["cx"][i], real["cy"][i])
    h = int(pop["hid"][i])
    return R.sim_stamp(H["raw"][h], H["fx"][h], H["fy"][h], pop["dx"][i], pop["dy"][i], pop["y"][i] == 2,
                       pop["par"][i], pop["clumps"][i], psf[pop["psf"][i]] if pop["psf"][i] >= 0 else None)


def reference_stamps(folder):
    H, pop, psf, real = load_inputs(folder)
    rows = reference_rows(pop, real)
    x = np.stack([render_row(k, i, H, pop, psf, real) for k, i in rows]).astype(np.float32)
    return dict(source=np.array([k for k, _ in rows], "<U4"), index=np.array([i for _, i in rows], np.int64), x=x,
                sha256=np.array([R.x_sha256(a) for a in x], "<U64"))


def norm_scales(folder, n=512):
    """Per-band robust noise (1.4826 MAD) of the raw bands in the outer ring (r > 54 px) of the first n hosts' centred
    stamps: the job's asinh scale, the same for a band's raw and subtracted channels."""
    H, _, _, _ = load_inputs(folder)
    yy, xx = np.mgrid[0:R.STAMP, 0:R.STAMP]
    ring = np.hypot(xx - R.HALF, yy - R.HALF) > 54
    out = []
    for k in range(5):
        v = np.concatenate([R.crop(H["raw"][h], 0, 0)[k][ring] for h in range(min(n, len(H["raw"])))])
        v = v[np.isfinite(v) & (v != 0)]
        m = np.median(v)
        out.append(float(1.4826 * np.median(np.abs(v - m))))
    return out


def npz_check(path):
    """The file holds only plain (non-object) arrays and loads with allow_pickle=False."""
    if path.suffix == ".npy":
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        return {"raw": (list(a.shape), a.dtype.str)}
    z = np.load(path, allow_pickle=False)
    out = {}
    for k in z.files:
        a = z[k]
        if a.dtype.hasobject:
            raise ValueError("object array in %s" % path)
        out[k] = (list(a.shape), a.dtype.str)
    return out


KIND_OF = {"cnn-hosts.npy": "hosts", "cnn-hostmeta.npz": "hostmeta", "cnn-psfs.npz": "psfs", "cnn-population.npz": "population", "cnn-real.npz": "real",
           "cnn-reference.npz": "reference"}


def manifest(folder, out):
    folder = Path(folder)
    rows = []
    for f in sorted(list(folder.glob("cnn-*.npz")) + list(folder.glob("cnn-*.npy"))):
        arrays = npz_check(f)
        first = sorted(arrays)[0] if f.suffix == ".npz" else "raw"
        rows.append(dict(name=f.name, kind=KIND_OF[f.name], bytes=f.stat().st_size, sha256=file_sha256(f),
                         n=int(arrays[first][0][0]) if arrays[first][0] else 1, arrays=arrays))
    _, pop, _, real = load_inputs(folder)
    counts = {}
    for split, name in ((0, "train"), (1, "val"), (2, "field")):
        for y in (-1, 0, 2):
            n = int(((pop["split"] == split) & (pop["y"] == y)).sum())
            if n:
                counts["%s_class_%d" % (name, y)] = n
    counts["hardneg"] = int((real["set"] == 1).sum())
    counts["eclipse"] = int((real["set"] == 3).sum())
    render_raw = (HERE / "cnn_render.py").read_bytes().replace(b"\r", b"")
    body = dict(version=VERSION, render_version=R.VERSION, render_sha256=hashlib.sha256(render_raw).hexdigest(),
                stamp=R.STAMP, host=R.HOST, channels=R.CHANNELS, bands=list(BANDS), dtype="float16",
                channel_order="raw f062..f213, then v1-host-subtracted f062..f213 (computed on the Apple M2 Max Mac)",
                classes={"0": "normal host", "1": "arc-like contaminant (v1 flag)", "2": "lens (simulated)",
                         "-1": "unlabelled (eclipse / field)"},
                counts=counts, norm_scale=norm_scales(folder), files=rows, total_bytes=sum(r["bytes"] for r in rows))
    pilot = json.loads((folder / "export.json").read_text()).get("pilot") if (folder / "export.json").exists() else 0
    if pilot:
        body = dict(pilot="PILOT set (export --pilot %d): not for training; replace with the full set before review" % pilot,
                    **body)
    Path(out).write_bytes((json.dumps(body, indent=1) + "\n").encode("utf8"))
    return body


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--scratch", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--n-train", type=int, default=40960)
    a.add_argument("--n-val", type=int, default=4096)
    a = sub.add_parser("export")
    a.add_argument("--scratch", required=True)
    a.add_argument("--plan", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--min-free-gb", type=float, default=20.0)
    a.add_argument("--pilot", type=int, default=0)
    a = sub.add_parser("manifest")
    a.add_argument("--inputs", required=True)
    a.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "plan":
        P = plan(a.scratch, a.n_train, a.n_val)
        Path(a.out).write_text(json.dumps(P))
        kinds = {}
        for s in P["stamps"]:
            kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        print(json.dumps(dict(kinds=kinds, prior=P["prior"], flags_found=P["flags_found"],
                              hardneg_excluded=P["hardneg_excluded"])))
    elif a.cmd == "export":
        try:
            print(json.dumps(export(a.scratch, a.plan, a.out, a.min_free_gb, a.pilot)))
        except SpaceStop as err:
            print("STOPPED (free-space guard):", err, flush=True)
            sys.exit(3)
    else:
        b = manifest(a.inputs, a.out)
        print(len(b["files"]), "files,", b["total_bytes"], "bytes")


if __name__ == "__main__":
    main()
