"""Acceptance test (2): v2 recall on the real ECLIPSE lenses, reported as k of n.

For every ECLIPSE object (grades A, B and C; the headline uses A and B) whose cell has all five coadds in one of the
--data directories, run v2 process() at
  (a) the ECLIPSE position itself (position-seeded: independent of any host-catalogue cut), and
  (b) the nearest v2-selected catalogue host (eclipse_hosts.select_hosts_v2) within 2.5", when it is > 0.2" away.
The lens counts as recovered at a level if either seed is detected / confirmed at the given thresholds (T, T_c and the
rule-C1 rule). Edge or gap cases (process() status not "ok" for both seeds) are excluded from n and listed.

Existing known-lens records from run_v2.py JSONL files can be reused with --reuse (seed (a) only).

  python known_v2.py --data DIR [DIR ...] --cache DIR --out FILE.jsonl [--reuse train_*.jsonl] [--T 1000 --Tc 500]
  python known_v2.py --summary FILE.jsonl [--T 1000 --Tc 500 --rule Rc]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

import v2core as V
import inject_v2 as I
import eclipse_hosts as EH


def jdump(o):
    return json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


def lens_cells(data_dirs):
    """Cells with all five coadds and a catalogue, by data dir (first dir wins)."""
    out = {}
    for d in data_dirs:
        for f in glob.glob(str(Path(d) / "*_f146_coadd.asdf")):
            cell = Path(f).name.split("_")[3]
            if cell not in out and len(glob.glob(str(Path(d) / ("*_%s_*_coadd.asdf" % cell)))) == 5 \
                    and glob.glob(str(Path(d) / ("*_%s_f146_cat.parquet" % cell))):
                out[cell] = d
    return out


def candidate_cells(data_dirs):
    """Only open cells whose catalogue hull contains an ECLIPSE position (eclipse_hosts containment)."""
    have = lens_cells(data_dirs)
    ecl = I.eclipse_positions()
    keep = {}
    import pyarrow.parquet as pq
    from scipy.spatial import Delaunay
    for cell, d in have.items():
        f = glob.glob(str(Path(d) / ("*_%s_f146_cat.parquet" % cell)))[0]
        t = pq.read_table(f, columns=["ra", "dec"])
        ra, dec = np.asarray(t.column("ra")), np.asarray(t.column("dec"))
        ra0, dec0 = float(np.nanmedian(ra)), float(np.nanmedian(dec))
        X, Y = EH.tangent(ra, dec, ra0, dec0)
        g = np.isfinite(X) & np.isfinite(Y)
        hull = Delaunay(np.c_[X[g], Y[g]])
        for era, edec, uid, grade in ecl:
            px, py = EH.tangent(np.array([era]), np.array([edec]), ra0, dec0)
            if hull.find_simplex(np.c_[px, py])[0] >= 0:
                keep.setdefault(cell, (d, []))[1].append((era, edec, uid, grade))
    return keep


def run(a):
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.read_text().splitlines() if l.strip()}
    fh = open(out, "a")
    for pat in a.reuse or []:
        for f in glob.glob(pat):
            for l in Path(f).read_text().splitlines():
                r = json.loads(l)
                if r.get("type") == "known":
                    key = "%s:pos" % r["id"]
                    if key not in done:
                        fh.write(jdump({"key": key, "id": r["id"], "grade": r["grade"], "cell": r["cell"], "seed": "eclipse_position",
                                        "x": r["x"], "y": r["y"], "res": r["res"], "reused_from": Path(f).name}) + "\n")
                        done.add(key)
    fh.flush()
    for cell, (d, lenses) in sorted(candidate_cells(a.data).items()):
        todo = [L for L in lenses if ("%s:pos" % L[2]) not in done or ("%s:host" % L[2]) not in done]
        if not todo:
            continue
        ctx = V.CellContext(d, cell, cache_dir=a.cache)
        sel = set(EH.select_hosts_v2(ctx.cat).tolist())
        for ra, dec, uid, grade in todo:
            x, y = (float(v) for v in ctx.cell.sky_to_pix(ra, dec))
            seeds = [("pos", "eclipse_position", x, y, None)]
            dx = ctx.cat["x_centroid"] - x
            dy = ctx.cat["y_centroid"] - y
            dist = np.hypot(dx, dy) * ctx.cell.pix
            cand = [i for i in np.argsort(dist)[:20] if dist[i] <= 2.5 and i in sel]
            if cand and dist[cand[0]] > 0.2:
                i = cand[0]
                seeds.append(("host", "v2_host_label_%d" % int(ctx.cat["label"][i]), float(ctx.cat["x_centroid"][i]),
                              float(ctx.cat["y_centroid"][i]), float(dist[i])))
            for tag, seed, sx, sy, off in seeds:
                key = "%s:%s" % (uid, tag)
                if key in done:
                    continue
                if not (np.isfinite(sx) and 0 < sx < ctx.cell.shape[1] and 0 < sy < ctx.cell.shape[0]):
                    r = {"status": "outside_cell"}
                else:
                    r = V.process(ctx, sx, sy)
                fh.write(jdump({"key": key, "id": uid, "grade": grade, "cell": cell, "seed": seed, "x": sx, "y": sy,
                                "seed_offset_as": off, "res": r}) + "\n")
                fh.flush()
                print(key, cell, seed, r.get("status"), r.get("score"), r.get("theta_e"), flush=True)
        del ctx
    fh.close()


def summary(a):
    recs = [json.loads(l) for l in Path(a.summary).read_text().splitlines() if l.strip()]
    by = {}
    for r in recs:
        by.setdefault(r["id"], []).append(r)
    rows, excluded = [], []
    for uid, rs in sorted(by.items()):
        ok = [r for r in rs if r["res"].get("status") == "ok"]
        if not ok:
            excluded.append({"id": uid, "grade": rs[0]["grade"], "cell": rs[0]["cell"],
                             "status": sorted({r["res"].get("status") for r in rs})})
            continue
        det = [V.decide(r["res"], a.T)["detected"] for r in ok]
        conf = [V.decide(r["res"], a.Tc, a.rule)["confirmed"] for r in ok]
        best = max(ok, key=lambda r: r["res"].get("score", -1e9))
        ch = best["res"].get("checks", {})
        rows.append({"id": uid, "grade": rs[0]["grade"], "cell": rs[0]["cell"], "detected": any(det), "confirmed": any(conf),
                     "best_seed": best["seed"], "score": best["res"].get("score"), "theta_e": best["res"].get("theta_e"),
                     "theta_e_sigma": best["res"].get("theta_e_sigma"),
                     "checks": {k: (ch.get(k) or {}).get("result") if isinstance(ch.get(k), dict) else ch.get(k)
                                for k in ("multiply_imaged", "counter", "colour", "tangential", "curvature")}})
    ab = [r for r in rows if r["grade"] in ("A", "B")]
    res = {"T": a.T, "Tc": a.Tc, "rule": a.rule or V.CONFIRM_RULE, "rows": rows, "excluded_edge_or_gap": excluded,
           "headline_AB": {"n": len(ab), "detected_k": sum(r["detected"] for r in ab),
                           "confirmed_k": sum(r["confirmed"] for r in ab)}}
    print(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--reuse", nargs="*")
    ap.add_argument("--summary")
    ap.add_argument("--T", type=float, default=1000.0)
    ap.add_argument("--Tc", type=float, default=500.0)
    ap.add_argument("--rule", default=None)
    a = ap.parse_args()
    summary(a) if a.summary else run(a)


if __name__ == "__main__":
    main()
