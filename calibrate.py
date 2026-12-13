"""Injection-recovery and random-sky null calibration on real Roman L3 skycells (attempt 2, amendment A2).

Records feature vectors, not only pass/fail, so that discriminating cuts can be chosen from null and injected
populations alone. Un-injected host runs are used only in memory as a baseline: an injected-arc match is not
counted as recovered when the same host already had a segment there (>= 0.5x the matched S/N) before injection.
No un-injected host feature or score is written.

Usage: python calibrate.py --data DIR --cell C [--cell C] --out features.json [--n-hosts 60] [--n-null 400]
"""
import argparse
import json
import time

import numpy as np
from scipy import ndimage

import cell as C
import criteria
import lenscore as lc

MAGS = [21.0, 22.0, 23.0, 24.0, 25.0]
THETA_E = [0.5, 0.8, 1.2, 1.8, 2.5]
SEED = 20261211
KEEP = ("sn_int", "sn_peak", "npix", "radius", "rad_width", "az_extent_deg", "tang_len", "length_width",
        "polar_elong", "misalign_deg", "curv_gain", "curv_radius", "curv_centre_off", "counter_sn",
        "sn_f062", "sn_f106", "sn_f146", "sn_f158", "sn_f213", "flux_f062", "flux_f106", "flux_f146",
        "flux_f158", "flux_f213")


def feat(a):
    return {k: a.get(k) for k in KEEP}


def injected_stamps(cell, psf, theta_e, mag, rng, half):
    n = 2 * half + 1
    cx = cy = float(half)
    bmax = 0.5 * theta_e
    rb, tb = bmax * np.sqrt(rng.random()), 2 * np.pi * rng.random()
    params = dict(beta_x=rb * np.cos(tb), beta_y=rb * np.sin(tb), re_src=rng.uniform(0.10, 0.30), n_src=1.0,
                  q_src=rng.uniform(0.5, 1.0), pa_src=rng.uniform(0, np.pi))
    total = lc.mag_to_mjysr_sum(mag, cell.pix)       # flat f_nu: same AB magnitude in every band
    stamps, mask = {}, None
    for b in list(cell.img) + ["stack"]:
        fw = psf.get(b, {}).get("fwhm_as") or psf["stack"]["fwhm_as"]
        img, m = lc.sis_lensed_source((n, n), cx, cy, cell.pix, theta_e, total=total, psf_fwhm=fw, **params)
        stamps[b] = img.astype(np.float32)
        if b == "stack":
            mask = m
    return stamps, mask, params


def on_mask(dil, cx, cy, ddx, ddy, pix):
    x, y = int(round(cx + ddx / pix)), int(round(cy + ddy / pix))
    return 0 <= y < dil.shape[0] and 0 <= x < dil.shape[1] and bool(dil[y, x])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-hosts", type=int, default=60)
    ap.add_argument("--n-null", type=int, default=400)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    out = {"seed": a.seed, "mags": MAGS, "theta_e": THETA_E, "geometry": criteria.GEOM, "host_mag": C.HOST_MAG,
           "cells": {}}
    for name in a.cell:
        rng = np.random.default_rng([a.seed, int(name[-5:-3]), int(name[-2:])])
        t0 = time.time()
        cl = C.Cell(a.data, name)
        cat = C.load_catalogue(cl.catfile)
        psf = C.measure_psf(cl, cat, {**cl.img, "stack": cl.stack})
        sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / cl.pix for b, v in psf.items()}
        half = int(round(C.HALF_AS / cl.pix))
        dil_it = int(round(0.2 / cl.pix))
        hosts = C.select_hosts(cat)
        rec = {"psf": psf, "n_hosts_in_cell": int(len(hosts)), "bands": sorted(cl.img)}
        null = []
        n_null = tries = 0
        while n_null < a.n_null and tries < 10 * a.n_null:
            tries += 1
            x, y = rng.uniform(half + 2, cl.shape[1] - half - 3), rng.uniform(half + 2, cl.shape[0] - half - 3)
            r = C.process_host(cl, x, y, sig)
            if r.get("status") != "ok":
                continue
            n_null += 1
            null.append([feat(s) for s in r["arcs"]])
        rec["null"] = {"n": n_null, "arcs_per_position": null}
        print(name, "null done", round(time.time() - t0), "s", flush=True)
        pick = rng.choice(hosts, size=min(a.n_hosts, len(hosts)), replace=False)
        base = {}
        inj = []
        for te in THETA_E:
            for mag in MAGS:
                for i in pick:
                    x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
                    if i not in base:
                        b0 = C.process_host(cl, x, y, sig)
                        base[i] = b0 if b0.get("status") == "ok" else None
                    if base[i] is None:
                        continue
                    stamps, mask, prm = injected_stamps(cl, psf, te, mag, rng, half)
                    r = C.process_host(cl, x, y, sig, inject=stamps)
                    if r.get("status") != "ok":
                        continue
                    cx, cy = r["centre"]
                    dil = ndimage.binary_dilation(mask, iterations=dil_it)
                    matched = []
                    for s in r["arcs"]:
                        if not on_mask(dil, cx, cy, s["mid_dx"], s["mid_dy"], cl.pix):
                            continue
                        pre = any(on_mask(dil, cx, cy, mx, my, cl.pix) and sn >= 0.5 * s["sn_int"]
                                  for mx, my, sn in base[i]["all_mid"])
                        matched.append(dict(feat(s), preexisting=bool(pre)))
                    inj.append({"theta_e": te, "mag": mag, "host_mag": float(cat["kron_abmag"][i]),
                                "beta": float(np.hypot(prm["beta_x"], prm["beta_y"])), "matched": matched})
            print(name, "theta_E", te, "done", round(time.time() - t0), "s", flush=True)
        rec["injection"] = inj
        rec["seconds"] = round(time.time() - t0, 1)
        out["cells"][name] = rec
        with open(a.out, "w") as f:
            json.dump(out, f, default=float)
    print("written", a.out)


if __name__ == "__main__":
    main()
