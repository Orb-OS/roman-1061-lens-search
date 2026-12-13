"""Score every scorable ECLIPSE lens in the footprint with v1, v2.1 and v3, and measure its host's prior features.

Pixels: the full local coadds when the lens's cell is local (v2core.CellContext), otherwise the ranged-read cutout
(data + err, five bands) written by fetch_eclipse_v3.py, loaded with v2/score_wide.WideContext (PSF from stars in
the cutout, else the median of the cached cells' empirical PSFs; noise calibrated on the cutout).
Centre: the nearest F146 catalogue row to the ECLIPSE position (the host as a field scan would see it).
Edge and gap cases are listed with the reason and not scored.

  python known_v3.py --plan PLAN.json --cutouts DIR --data DIR [DIR ...] --cache DIR --out FILE.jsonl
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3core as W          # noqa: E402
import v2core as V          # noqa: E402
import hostprior as HP      # noqa: E402
import score_wide as SW     # noqa: E402
import bright_topup as BT   # noqa: E402
from run_v3 import v1_cuts, v1_score, jdump   # noqa: E402

C = V.C
LOCAL = {"EUCL-DR1-L003345": "054m53x63y64", "EUCL-DR1-L012487": "054m53x63y64"}


def nearest(cat, ra, dec):
    d = np.hypot((cat["ra"] - ra) * np.cos(np.radians(dec)), cat["dec"] - dec) * 3600
    i = int(np.argmin(d))
    return i, float(d[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--cutouts", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--catalogues", nargs="+", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prior-only", action="store_true", help="host prior features only (no v1/v2/v3 fits)")
    ap.add_argument("--stamps", help="also write embed_v3 seed stamps of the scorable hosts to this NPZ")
    a = ap.parse_args()
    ecl = {e["Unique_Identifier"]: e for e in json.loads((V.EXP / "inventory" / "eclipse-in-footprint.json").read_text())}
    plan = {p["uid"]: p for p in json.loads(Path(a.plan).read_text())}
    cuts = v1_cuts()
    done = set()
    if Path(a.out).exists():
        done = {json.loads(l)["id"] for l in Path(a.out).read_text().splitlines() if l.strip()}
    fh = open(a.out, "a")
    cells = BT.cells_with_coadds(a.data)
    ctxs = {}
    stamps = []
    for uid, e in ecl.items():
        if uid in done:
            continue
        ra, dec = float(e["RA_obj"]), float(e["DEC_obj"])
        rec = {"id": uid, "grade": e["Expert_Grade"], "ra": ra, "dec": dec}
        if uid in LOCAL:
            cell = LOCAL[uid]
            if cell not in ctxs:
                ctxs[cell] = V.CellContext(cells[cell], cell, cache_dir=a.cache)
            ctx = ctxs[cell]
            i, d = nearest(ctx.cat, ra, dec)
            x, y = float(ctx.cat["x_centroid"][i]), float(ctx.cat["y_centroid"][i])
            src = "full local coadds"
            catrow = {k: ctx.cat[k][i] for k in ("label", "kron_abmag", "fluxfrac_radius_50", "is_extended",
                                                 "ellipticity", "orientation_pix")}
        elif uid in plan and plan[uid]["status"] == "fetch":
            p = plan[uid]
            cell = p["cell"]
            npz = glob.glob(str(Path(a.cutouts) / ("%s_%s_%d_e*.npz" % (uid[-7:], cell, p["label"]))))
            if not npz:
                rec.update(status="cutout missing", cell=cell)
                fh.write(jdump(rec) + "\n")
                continue
            catf = [f for d_ in a.catalogues for f in glob.glob(str(Path(d_) / ("*_%s_f146_cat.parquet" % cell)))][0]
            cat = C.load_catalogue(catf)
            ctx = SW.WideContext(npz[0], cat, p["label"], a.cache)
            x, y = ctx.x, ctx.y
            j = int(np.where(cat["label"] == p["label"])[0][0])
            d = p["dist_as"]
            src = "ranged-read cutout %s (PSF %s)" % (Path(npz[0]).name, sorted({v["kind"] for v in ctx.psf_info.values()}))
            catrow = {k: cat[k][j] for k in ("label", "kron_abmag", "fluxfrac_radius_50", "is_extended",
                                             "ellipticity", "orientation_pix")}
        else:
            rec.update(status=(plan.get(uid) or {}).get("status", "not planned"), cell=(plan.get(uid) or {}).get("cell"))
            fh.write(jdump(rec) + "\n")
            fh.flush()
            print(uid, rec["status"], flush=True)
            continue
        cl = ctx.cell
        if a.stamps:
            import embed_v3 as EM
            q = 1.0 - float(catrow["ellipticity"]) if np.isfinite(catrow["ellipticity"]) else 0.8
            phi = np.radians(float(catrow["orientation_pix"])) if np.isfinite(catrow["orientation_pix"]) else 0.0
            st = EM.stamp(cl.img, cl.err, x, y, EM.kernels(ctx.psf), q, phi)
            if st is not None and bool(catrow["is_extended"]):
                stamps.append((uid, e["Expert_Grade"], cell, int(catrow["label"]), st))
        sig = {b: ctx.psf_info[b]["fwhm_as"] / 2.355 / V.PIX for b in ctx.psf_info}
        col = HP.colours(cl.img, ctx.psf, x, y)
        prior = {"m146": float(catrow["kron_abmag"]), "r50": float(catrow["fluxfrac_radius_50"]), **col}
        if a.prior_only:
            rec.update(status="prior_only", cell=cell, source=src, label=int(catrow["label"]), dist_as=d,
                       is_extended=bool(catrow["is_extended"]), prior_features=prior, psf_kind=W.psf_kinds(ctx))
            fh.write(jdump(rec) + "\n")
            fh.flush()
            print(uid, cell, prior, flush=True)
            continue
        res = W.cascade(ctx, x, y)
        rec.update(status="scored", cell=cell, source=src, label=int(catrow["label"]), dist_as=d, x=x, y=y,
                   is_extended=bool(catrow["is_extended"]), prior_features=prior,
                   v1=v1_score(cl, x, y, sig, cuts), res=res)
        import add_sigs_v3 as AS                     # S2/S4 (amendment A-2), same code as training/held-out
        rec["sigs"] = AS.signatures(ctx, x, y)
        fh.write(jdump(rec) + "\n")
        fh.flush()
        s1 = res["stage1"]
        print(uid, cell, "stage-1 dBIC", s1.get("score"), "gated", res.get("gated"), "ensemble",
              (res.get("ensemble") or {}).get("score"), "thetaE", W.theta_e(res), "cd_mf", s1["v3"].get("cd_mf_sn"),
              "v1", rec["v1"]["passes_v1"], flush=True)
    fh.close()
    if a.stamps and stamps:
        np.savez_compressed(a.stamps, ids=np.array([s[0] for s in stamps]), grades=np.array([s[1] for s in stamps]),
                            cells=np.array([s[2] for s in stamps]), labels=np.array([s[3] for s in stamps]),
                            stamps=np.array([s[4] for s in stamps]))


if __name__ == "__main__":
    main()
