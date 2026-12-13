"""Apply predeclared rule A2 to calibration feature files: choose the cut combination, write cuts.json and the
completeness grid. Usage: python select_cuts.py feat_a.json [feat_b.json ...] --out cuts.json"""
import argparse
import itertools
import json

import numpy as np

import criteria

MENU = {"T": [20, 30, 50, 80, 120, 200], "min_az": [25, 40, 60], "max_radw": [None, 0.60, 0.45, 0.35],
        "curv": [False, True], "min_bands": [2, 3]}
OBJ_TE = [0.8, 1.2, 1.8, 2.5]
OBJ_MAG = [21.0, 22.0, 23.0]
NULL_MAX = 0.02


def passes(a, c):
    """Base geometry from criteria.GEOM (A1 version) plus the menu cuts."""
    g = dict(criteria.GEOM)
    g["min_az_deg"] = max(g["min_az_deg"], c["min_az"])
    g["min_bands"] = c["min_bands"]
    if not criteria.passes(a, c["T"], g):
        return False
    if c["max_radw"] is not None and a["rad_width"] > c["max_radw"]:
        return False
    if c["curv"] and a["tang_len"] >= 0.6:
        rc, off = a.get("curv_radius"), a.get("curv_centre_off")
        if rc is None or off is None or not np.isfinite(rc) or not np.isfinite(off):
            return False
        if not (0.5 <= rc / a["radius"] <= 2.0) or off / a["radius"] > 0.6:
            return False
    return True


def evaluate(files, c):
    nnull = nflag = 0
    grid = {}
    for f in files:
        for cell in f["cells"].values():
            for arcs in cell["null"]["arcs_per_position"]:
                nnull += 1
                nflag += any(passes(a, c) for a in arcs)
            for r in cell["injection"]:
                k = (r["theta_e"], r["mag"])
                n, h = grid.get(k, (0, 0))
                hit = any(passes(a, c) and not a["preexisting"] for a in r["matched"])
                grid[k] = (n + 1, h + hit)
    obj = np.mean([grid[(t, m)][1] / max(grid[(t, m)][0], 1) for t in OBJ_TE for m in OBJ_MAG if (t, m) in grid])
    return nflag / max(nnull, 1), float(obj), grid, nnull


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = [json.load(open(p)) for p in a.files]
    rows = []
    for vals in itertools.product(*MENU.values()):
        c = dict(zip(MENU, vals))
        null, obj, grid, nnull = evaluate(files, c)
        active = (c["min_az"] > 25) + (c["max_radw"] is not None) + c["curv"] + (c["min_bands"] > 2)
        rows.append((c, null, obj, active, grid))
    ok = [r for r in rows if r[1] <= NULL_MAX]
    calibrated = bool(ok)
    if ok:
        best = sorted(ok, key=lambda r: (-r[2], r[3], -r[0]["T"]))[0]
    else:
        best = sorted(rows, key=lambda r: (r[1], -r[2]))[0]
    c, null, obj, active, grid = best
    out = {"rule": "A2", "calibrated": calibrated, "cuts": c, "null_flag_rate": null, "n_null": rows and nnull,
           "objective_mean_completeness": obj,
           "completeness": {"%.1f|%.1f" % k: {"n": v[0], "recovered": v[1], "frac": v[1] / max(v[0], 1)}
                            for k, v in sorted(grid.items())},
           "frontier": [{"cuts": r[0], "null": r[1], "obj": r[2]} for r in sorted(rows, key=lambda r: r[1])[:15]]}
    json.dump(out, open(a.out, "w"), indent=1)
    print("calibrated" if calibrated else "UNCALIBRATED", json.dumps(c), "null=%.4f" % null, "obj=%.3f" % obj)
    te = sorted({k[0] for k in grid})
    mg = sorted({k[1] for k in grid})
    print("theta_E \\ mag " + " ".join("%5.1f" % m for m in mg))
    for t in te:
        print("%5.1f        " % t + " ".join("%4d%%" % (100 * grid[(t, m)][1] / max(grid[(t, m)][0], 1)) for m in mg))


if __name__ == "__main__":
    main()
