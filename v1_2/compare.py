"""Paired v1 vs v1.2 measurement on real Roman L3 cells with v1's injection machinery (calibrate.py, imported).

For each cell: the SAME random null positions and the SAME injections (calibrate.injected_stamps, same RNG stream) go
through v1 (cell.process_host) and v1.2 (cell12.process_host). Records, per version, calibrate.py-format feature
files (so select_cuts.evaluate / validate.upper95 score them unchanged) plus arc-light retention per injection:
    retention = sum over the injected source mask of (stack residual with injection - residual without) / injected flux
using each version's own host model on the detection stack.

Usage: python compare.py --cell C [--cell C] --out PREFIX [--n-null 400] [--n-hosts 15] [--grid obj|full]
Writes PREFIX_v1.json, PREFIX_v12.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(HERE))
import calibrate as CAL     # noqa: E402  (v1 injection machinery, read-only)
import cell as C            # noqa: E402
import cell12 as C12        # noqa: E402
import criteria             # noqa: E402
import lenscore as lc       # noqa: E402

DATA = "<HOME>/AppData/Local/Temp/claude/s/034032520600/scratchpad/data"
GRIDS = {"obj": ([0.8, 1.2, 1.8, 2.5], [21.0, 22.0, 23.0]), "full": (CAL.THETA_E, CAL.MAGS)}


def stack_res(version, cut, valid, cx, cy, rmax):
    if version == "v1":
        return lc.host_model(cut, valid, cx, cy, rmax)[1]
    return C12.host_model12(cut, valid, cx, cy, rmax)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-null", type=int, default=400)
    ap.add_argument("--n-hosts", type=int, default=15)
    ap.add_argument("--grid", default="obj")
    ap.add_argument("--seed", type=int, default=CAL.SEED + 12)
    a = ap.parse_args()
    TES, MAGS = GRIDS[a.grid]
    procs = {"v1": C.process_host, "v12": C12.process_host}
    outs = {v: {"seed": a.seed, "mags": MAGS, "theta_e": TES, "geometry": criteria.GEOM, "version": v, "cells": {}}
            for v in procs}
    for name in a.cell:
        rng = np.random.default_rng([a.seed, int(name[-5:-3]), int(name[-2:])])
        t0 = time.time()
        cl = C.Cell(DATA, name)
        cat = C.load_catalogue(cl.catfile)
        psf = C.measure_psf(cl, cat, {**cl.img, "stack": cl.stack})
        sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / cl.pix for b, v in psf.items()}
        half = int(round(C.HALF_AS / cl.pix))
        rmax = C.RMAX_MODEL_AS / cl.pix
        dil_it = int(round(0.2 / cl.pix))
        hosts = C.select_hosts(cat)
        rec = {v: {"psf": psf, "n_hosts_in_cell": int(len(hosts)), "bands": sorted(cl.img)} for v in procs}
        null = {v: [] for v in procs}
        n_null = tries = 0
        while n_null < a.n_null and tries < 10 * a.n_null:
            tries += 1
            x, y = rng.uniform(half + 2, cl.shape[1] - half - 3), rng.uniform(half + 2, cl.shape[0] - half - 3)
            rr = {v: f(cl, x, y, sig) for v, f in procs.items()}
            if any(r.get("status") != "ok" for r in rr.values()):
                continue
            n_null += 1
            for v in procs:
                null[v].append([CAL.feat(s) for s in rr[v]["arcs"]])
        for v in procs:
            rec[v]["null"] = {"n": n_null, "arcs_per_position": null[v]}
        print(name, "null done", n_null, round(time.time() - t0), "s", flush=True)
        pick = rng.choice(hosts, size=min(a.n_hosts, len(hosts)), replace=False)
        base = {}
        inj = {v: [] for v in procs}
        for te in TES:
            for mag in MAGS:
                for i in pick:
                    x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
                    if i not in base:
                        b0 = {v: f(cl, x, y, sig) for v, f in procs.items()}
                        cut, cen = cl.cutout(cl.stack, x, y, half)
                        ok = all(r.get("status") == "ok" for r in b0.values()) and cut is not None
                        if ok:
                            valid = np.isfinite(cut)
                            cut0 = np.where(valid, cut, 0.0)
                            b0["_cut"] = (cut0, valid, cen)
                            b0["_res0"] = {v: stack_res(v, cut0, valid, cen[0], cen[1], rmax) for v in procs}
                        base[i] = b0 if ok else None
                    if base[i] is None:
                        continue
                    stamps, mask, prm = CAL.injected_stamps(cl, psf, te, mag, rng, half)
                    rr = {v: f(cl, x, y, sig, inject=stamps) for v, f in procs.items()}
                    if any(r.get("status") != "ok" for r in rr.values()):
                        continue
                    cut0, valid, cen = base[i]["_cut"]
                    cuti = np.where(valid, cut0 + stamps["stack"], 0.0)
                    region = mask & valid
                    for v in procs:
                        r = rr[v]
                        cx, cy = r["centre"]
                        dil = ndimage.binary_dilation(mask, iterations=dil_it)
                        matched = []
                        for s in r["arcs"]:
                            if not CAL.on_mask(dil, cx, cy, s["mid_dx"], s["mid_dy"], cl.pix):
                                continue
                            pre = any(CAL.on_mask(dil, cx, cy, mx, my, cl.pix) and sn >= 0.5 * s["sn_int"]
                                      for mx, my, sn in base[i][v]["all_mid"])
                            matched.append(dict(CAL.feat(s), preexisting=bool(pre)))
                        resi = stack_res(v, cuti, valid, cen[0], cen[1], rmax)
                        tot = float(stamps["stack"][region].sum())
                        ret = float((resi[region] - base[i]["_res0"][v][region]).sum() / tot) if tot > 0 else None
                        inj[v].append({"theta_e": te, "mag": mag, "host_mag": float(cat["kron_abmag"][i]),
                                       "beta": float(np.hypot(prm["beta_x"], prm["beta_y"])), "matched": matched,
                                       "retention": ret})
            print(name, "theta_E", te, "done", round(time.time() - t0), "s", flush=True)
        for v in procs:
            rec[v]["injection"] = inj[v]
            rec[v]["seconds"] = round(time.time() - t0, 1)
            outs[v]["cells"][name] = rec[v]
            with open("%s_%s.json" % (a.out, v), "w") as f:
                json.dump(outs[v], f, default=float)
        del cl
    print("written", a.out)


if __name__ == "__main__":
    main()
