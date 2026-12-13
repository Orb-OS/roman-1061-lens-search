"""Rescore a search run's flagged hosts with detector v2.

Input: a search_v1-format directory (search-<cell>.json with hosts[].passes_v1, and review/<cell>/<cell>_<label>.npz
cutouts). Each flagged host is scored from the full coadds when the cell's files are in --data (preferred: 12"
cutout, per-pixel err, cell PSF and noise calibration); otherwise from its NPZ cutout (9.2" box, err from the
cutout's own sky scatter, PSF/noise from the --cache context if present, else Gaussian/defaults; flagged NPZ).

  python rescore.py --search DIR --data DIR --cache DIR --out FILE.jsonl [--cells c1 c2] [--extra cell:label ...]
  python rescore.py --added-hosts --data DIR --cache DIR --out FILE.jsonl --cells c1 [c2 ...]
      "added hosts only" (amendment D4): in each listed cell (all five coadds in --data), score only the hosts v2
      selects that v1 never did because of its bright limit: is_extended and finite F146 kron AB < 15
      (eclipse_hosts.added_hosts_v2). Lets every v1-scored cell be topped up without rescoring it.
  python rescore.py --summary FILE.jsonl --T 50 --theta-conf 1.2 [--top 10]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

import v2core as V

FWHM_DEFAULT = {"f062": 0.220, "f106": 0.232, "f146": 0.256, "f158": 0.267, "f213": 0.319, "stack": 0.251}
NOISE_DEFAULT = {"s": 0.45, "f": 5.5, "sm_ratio": 0.58}


class NpzCell:
    cutout = V.C.Cell.cutout

    def __init__(self, npz, noise):
        d = np.load(npz)
        n0 = d["stack"].shape[0]
        N = 2 * (V.HALF + 30) + 1
        self.shape = (N, N)
        self.pix = V.PIX
        o = N // 2 - n0 // 2
        self.x = self.y = float(N // 2)
        self.img, self.err = {}, {}
        yy, xx = np.mgrid[0:n0, 0:n0]
        far = np.hypot(xx - n0 // 2, yy - n0 // 2) * V.PIX > 3.5
        for b in list(V.BANDS) + ["stack"]:
            if b not in d.files:
                continue
            a = np.full(self.shape, np.nan, np.float32)
            a[o:o + n0, o:o + n0] = d[b]
            v = d[b][far & np.isfinite(d[b])]
            sig = 1.4826 * np.median(np.abs(v - np.median(v)))
            e = np.full(self.shape, sig / noise.get(b, NOISE_DEFAULT)["s"], np.float32)
            if b == "stack":
                self.stack, self.stack_err = a, e
            else:
                self.img[b], self.err[b] = a, e


class NpzContext:
    def __init__(self, npz, cell, cache_dir):
        meta = Path(cache_dir or ".") / ("ctx_%s.json" % cell)
        if meta.exists():
            m = json.loads(meta.read_text())
            z = np.load(meta.with_suffix(".npz"))
            self.psf = {k: z[k] for k in z.files}
            self.noise, self.psf_info = m["noise"], m["psf_info"]
            self.source = "npz + cell context cache"
        else:
            self.psf = {b: V.gauss_psf(f) for b, f in FWHM_DEFAULT.items()}
            self.psf_info = {b: {"kind": "gaussian", "fwhm_as": f} for b, f in FWHM_DEFAULT.items()}
            self.noise = {b: dict(NOISE_DEFAULT) for b in FWHM_DEFAULT}
            self.source = "npz + default Gaussian PSF/noise (UNVERIFIED calibration)"
        self.cell = NpzCell(npz, self.noise)
        self.name = cell
        self.bands = [b for b in V.BANDS if b in self.cell.img]


def flagged(search_dir):
    out = []
    for f in sorted(glob.glob(str(Path(search_dir) / "search-*.json"))):
        d = json.loads(Path(f).read_text())
        cell = d["summary"]["cell"]
        for h in d["hosts"]:
            if h.get("passes_v1"):
                v1 = max((a.get("sn_int", 0) for a in h.get("arcs", [])), default=None)
                out.append({"cell": cell, "label": int(h["label"]), "ra": h["ra"], "dec": h["dec"], "x": h["x"],
                            "y": h["y"], "mag_f146": h.get("mag_f146"), "v1_max_sn_int": v1})
    return out


def has_coadds(data, cell):
    return len(glob.glob(str(Path(data) / ("*_%s_*_coadd.asdf" % cell)))) == 5


def run_added(a):
    import eclipse_hosts as EH
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.read_text().splitlines() if l.strip()}
    fh = open(out, "a")
    for cell in a.cells or []:
        if not has_coadds(a.data, cell):
            print(cell, "skipped: not all five coadds in --data", flush=True)
            continue
        ctx = V.CellContext(a.data, cell, cache_dir=a.cache)
        idx = EH.added_hosts_v2(ctx.cat)
        print(cell, "added hosts (is_extended, F146 < 15):", len(idx), flush=True)
        for i in idx:
            key = "%s_%d" % (cell, int(ctx.cat["label"][i]))
            if key in done:
                continue
            x, y = float(ctx.cat["x_centroid"][i]), float(ctx.cat["y_centroid"][i])
            r = V.process(ctx, x, y) if np.isfinite(x) and np.isfinite(y) else {"status": "bad_centroid"}
            rec = {"cell": cell, "label": int(ctx.cat["label"][i]), "ra": float(ctx.cat["ra"][i]),
                   "dec": float(ctx.cat["dec"][i]), "x": x, "y": y, "mag_f146": float(ctx.cat["kron_abmag"][i]),
                   "selection": "v2_added_bright", "key": key, "source": "coadds", "res": r}
            fh.write(json.dumps(rec, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)) + "\n")
            fh.flush()
            print(key, r.get("status"), round(r.get("score", 0) or 0, 1), r.get("theta_e"), flush=True)
        del ctx
    fh.close()


def run(a):
    flags = flagged(a.search)
    if a.cells:
        flags = [f for f in flags if f["cell"] in a.cells]
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.read_text().splitlines() if l.strip()}
    fh = open(out, "a")
    for cell in sorted({f["cell"] for f in flags}):
        todo = [f for f in flags if f["cell"] == cell and "%s_%d" % (cell, f["label"]) not in done]
        if not todo:
            continue
        ctx = V.CellContext(a.data, cell, cache_dir=a.cache) if has_coadds(a.data, cell) else None
        for f in todo:
            key = "%s_%d" % (cell, f["label"])
            if ctx is not None:
                r = V.process(ctx, f["x"], f["y"])
                src = "coadds"
            else:
                npz = Path(a.search) / "review" / cell / (key + ".npz")
                if not npz.exists():
                    print(key, "skipped: NPZ not present yet (rerun to resume)", flush=True)
                    continue
                nctx = NpzContext(npz, cell, a.cache)
                # The NPZ is centred on round(x), round(y) (cell.Cell.cutout convention); restore the catalogue
                # sub-pixel centre. Without it the control L003345 scored dBIC -5896 instead of +1277 (v2 is
                # sensitive to a 0.3 px host-centre change; see PREDECLARATION_v2.md post-checkpoint note D5).
                fx, fy = f["x"] - round(f["x"]), f["y"] - round(f["y"])
                r = V.process(nctx, nctx.cell.x + fx, nctx.cell.y + fy)
                src = nctx.source
            rec = dict(f, key=key, source=src, res=r)
            fh.write(json.dumps(rec, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)) + "\n")
            fh.flush()
            print(key, src, round(r.get("score", 0), 1), r.get("theta_e"), round(r.get("seconds", 0), 1), flush=True)
        del ctx
    fh.close()


def summary(a):
    recs = [json.loads(l) for l in Path(a.summary).read_text().splitlines() if l.strip()]
    named = {"054m53x61y65_46": "possible", "054m53x61y59_221": "possible", "054m53x62y63_192": "possible",
             "054m53x63y64_212": "control L003345 (ECLIPSE A)"}
    rows = []
    for r in recs:
        res = r["res"]
        d = {"detected": V.decide(res, a.T)["detected"],
             "confirmed": V.decide(res, a.Tc if a.Tc is not None else a.T, a.rule)["confirmed"]}
        ch = res.get("checks", {})
        te = res.get("theta_e")
        rows.append({"key": r["key"], "role": named.get(r["key"], ""), "score": res.get("score", 0.0),
                     "theta_e": te, "theta_e_sigma": res.get("theta_e_sigma"),
                     "detected": d["detected"], "confirmed": d["confirmed"],
                     "in_confirmable_range": bool(te is not None and a.theta_conf is not None and te >= a.theta_conf),
                     "multiply_imaged": ch.get("multiply_imaged"),
                     "counter": (ch.get("counter") or {}).get("result"),
                     "counter_sn_pred": (ch.get("counter") or {}).get("sn_pred"),
                     "counter_sn_obs": (ch.get("counter") or {}).get("sn_obs"),
                     "colour": (ch.get("colour") or {}).get("result"),
                     "tangential": (ch.get("tangential") or {}).get("result"),
                     "curvature": (ch.get("curvature") or {}).get("result"),
                     "screened": res.get("screened"), "seconds": res.get("seconds"), "source": r.get("source")})
    rows.sort(key=lambda x: -(x["score"] or 0))
    for i, x in enumerate(rows):
        x["rank"] = i + 1
    print("| rank | host | role | dBIC | theta_E | det | conf | in range | multi | counter (pred/obs S/N) | colour | tang | curv |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    show = rows[:a.top] + [x for x in rows[a.top:] if x["role"]]
    for x in show:
        cp = "%s (%s/%s)" % (x["counter"], "%.1f" % x["counter_sn_pred"] if x["counter_sn_pred"] is not None else "-",
                             "%.1f" % x["counter_sn_obs"] if x["counter_sn_obs"] is not None else "-")
        print("| %d | %s | %s | %.1f | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            x["rank"], x["key"], x["role"], x["score"],
            "%.2f +/- %.2f" % (x["theta_e"], x["theta_e_sigma"]) if x["theta_e"] is not None else "-",
            "Y" if x["detected"] else "n", "Y" if x["confirmed"] else "n", "Y" if x["in_confirmable_range"] else "n",
            x["multiply_imaged"], cp, x["colour"], x["tangential"], x["curvature"]))
    n = len(rows)
    print("\n%d flags rescored; detected %d; confirmed %d; screened %d; mean %.1f s/host" % (
        n, sum(x["detected"] for x in rows), sum(x["confirmed"] for x in rows), sum(bool(x["screened"]) for x in rows),
        np.mean([x["seconds"] or 0 for x in rows])))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(rows, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search")
    ap.add_argument("--data")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--cells", nargs="*")
    ap.add_argument("--summary")
    ap.add_argument("--added-hosts", action="store_true")
    ap.add_argument("--T", type=float, default=1000.0)      # rule T1 detection threshold (training)
    ap.add_argument("--Tc", type=float, default=500.0)      # rule C1 confirmation threshold (training)
    ap.add_argument("--rule", default=None)                  # rule C1 confirmation rule; default v2core.CONFIRM_RULE
    ap.add_argument("--theta-conf", type=float, default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--json-out")
    a = ap.parse_args()
    if a.summary:
        summary(a)
    elif a.added_hosts:
        run_added(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
