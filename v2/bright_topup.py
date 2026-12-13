"""Bright-host top-up with v1 and v2 (instructed by Ops via the lead, 11 Dec 2026).

For every cell with all five coadds in one of the --data directories (first directory wins), score the hosts v1 never
selected because of its bright limit (is_extended and finite F146 kron AB < 15; eclipse_hosts.added_hosts_v2):
  * v1: cell.process_host with the cell's v1 PSF sigmas (as search.py), and passes_v1 = any arc passing
    select_cuts.passes with calibration/cuts.json (the adopted v1 cuts);
  * v2: v2core.process (reused from an earlier v2 JSONL with --reuse when the key matches).
Writes one JSON line per host (resumable).

  python bright_topup.py --data DIR [DIR ...] --cache DIR --out FILE.jsonl [--reuse FILE.jsonl ...] [--cells ...]
  python bright_topup.py --summary FILE.jsonl
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

import v2core as V
import eclipse_hosts as EH

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cell as C            # noqa: E402
import select_cuts          # noqa: E402


def jdump(o):
    return json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


def cells_with_coadds(dirs):
    out = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "*_f146_coadd.asdf")):
            cell = Path(f).name.split("_")[3]
            if cell in out:
                continue
            if len(glob.glob(str(Path(d) / ("*_%s_*_coadd.asdf" % cell)))) == 5 and \
                    glob.glob(str(Path(d) / ("*_%s_f146_cat.parquet" % cell))):
                out[cell] = d
    return out


def run(a):
    cuts_p = ROOT / "calibration" / "cuts.json"
    cuts = json.loads(cuts_p.read_text())["cuts"]
    reuse = {}
    for f in a.reuse or []:
        for l in Path(f).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                reuse[r["key"]] = r["res"]
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.read_text().splitlines() if l.strip()}
    fh = open(out, "a")
    cells = cells_with_coadds(a.data)
    for cell, d in sorted(cells.items()):
        if a.cells and cell not in a.cells:
            continue
        ctx = None
        cat = C.load_catalogue(glob.glob(str(Path(d) / ("*_%s_f146_cat.parquet" % cell)))[0])
        idx = EH.added_hosts_v2(cat)
        todo = [i for i in idx if "%s_%d" % (cell, int(cat["label"][i])) not in done]
        print(cell, d, "bright hosts:", len(idx), "to do:", len(todo), flush=True)
        if not todo:
            continue
        ctx = V.CellContext(d, cell, cache_dir=a.cache)
        cl = ctx.cell
        psf = C.measure_psf(cl, ctx.cat, {**cl.img, "stack": cl.stack})
        sig = {b: (v["fwhm_as"] or 0.25) / 2.355 / cl.pix for b, v in psf.items()}
        for i in todo:
            key = "%s_%d" % (cell, int(cat["label"][i]))
            x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
            r1 = C.process_host(cl, x, y, sig) or {"status": "none"}
            arcs = r1.get("arcs", [])
            p1 = any(select_cuts.passes(arc, cuts) for arc in arcs)
            if key in reuse:
                r2, src2 = reuse[key], "reused"
            else:
                r2, src2 = V.process(ctx, x, y), "computed"
            d2 = {"detected": V.decide(r2, a.T)["detected"], "confirmed": V.decide(r2, a.Tc, a.rule)["confirmed"]}
            rec = {"key": key, "cell": cell, "label": int(cat["label"][i]), "ra": float(cat["ra"][i]),
                   "dec": float(cat["dec"][i]), "x": x, "y": y, "mag_f146": float(cat["kron_abmag"][i]),
                   "v1": {"status": r1.get("status"), "passes_v1": p1, "n_arcs_geom": len(arcs),
                          "max_sn_int": max((arc.get("sn_int", 0) for arc in arcs), default=None)},
                   "v2_source": src2, "v2_decision": d2, "res": r2}
            fh.write(jdump(rec) + "\n")
            fh.flush()
            print(key, "v1", r1.get("status"), p1, "| v2", r2.get("status"), round(r2.get("score", 0) or 0, 1),
                  d2, flush=True)
        del ctx, cl
    fh.close()


def summary(a):
    recs = [json.loads(l) for l in Path(a.summary).read_text().splitlines() if l.strip()]
    print("| host | F146 | v1 status | passes v1 | v2 dBIC | theta_E | v2 det | v2 conf |")
    print("|---|---|---|---|---|---|---|---|")
    for r in sorted(recs, key=lambda r: -(r["res"].get("score") or 0)):
        res = r["res"]
        print("| %s | %.2f | %s | %s | %.0f | %s | %s | %s |" % (
            r["key"], r["mag_f146"], r["v1"]["status"], r["v1"]["passes_v1"], res.get("score") or 0,
            "%.2f" % res["theta_e"] if res.get("theta_e") is not None else "-",
            r["v2_decision"]["detected"], r["v2_decision"]["confirmed"]))
    print("\n%d bright hosts in %d cells; passes v1 %d; v2 detected %d; v2 confirmed %d" % (
        len(recs), len({r["cell"] for r in recs}), sum(r["v1"]["passes_v1"] for r in recs),
        sum(r["v2_decision"]["detected"] for r in recs), sum(r["v2_decision"]["confirmed"] for r in recs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--reuse", nargs="*")
    ap.add_argument("--cells", nargs="*")
    ap.add_argument("--summary")
    ap.add_argument("--T", type=float, default=1000.0)
    ap.add_argument("--Tc", type=float, default=500.0)
    ap.add_argument("--rule", default=None)
    a = ap.parse_args()
    summary(a) if a.summary else run(a)


if __name__ == "__main__":
    main()
