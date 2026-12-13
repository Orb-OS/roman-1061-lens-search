"""Held-out rerun of the kept signatures (S2, S4, S5, S7 with the FROZEN classifier) on new injections in the
held-out cells, against host-matched nulls, with artefact checks (lead + Ops conditions, 11 Dec 2026).

Fixed before any held-out score was seen:
  cells        61y59, 61y61, 62y57, 63y58 (never used for development positives)
  hosts        the v2 matched-host pool in each cell (inject_v2.matched_hosts: extended, F146 kron 18.5-21, red half
               by F062-F146 core colour, edge-safe, >= 8" from every ECLIPSE object), randomly split (seed below) into
               HB = 10 injection hosts and MN = 20 matched null hosts; v2's own 10 held-out null_matched hosts per cell
               are kept separately (they carry v2's held-out injections, set A)
  set B (primary, NEW population and seed; ECLIPSE-like route of v3/inject_v3 with real empirical PSFs):
               4 injections per HB host; theta_E log-normal median 0.85" sigma_ln 0.4 truncated 0.3-2.5" (inject_v3);
               source SERSIC n ~ U(0.5, 3.0) (development: exponential n = 1); r_e log-uniform 0.03-0.40" (dev
               0.05-0.25"); q_src U(0.3, 1.0) (dev 0.4-1.0); 0-2 clumps, total fraction U(0.05, 0.3) (dev 0-3, 0.1-0.4);
               SED = L003345's measured arc SED (inject_v3) with power-law tilt t ~ N(+0.2, 0.7) (dev: v2 colour
               N(0.8, 0.4) / v3 tilt N(0, 0.5)); lensed F146 AB U(21.5, 25.0); lens SIE from the host catalogue shape,
               shear and source offset as inject_v2.draw_params; PSF = the PARTNER cell's empirical PSF (as v2/v3)
               generator seed SEED_B + cell index (development used 20261211-based seeds and v2's own)
  artefact sets (same parameters as the first N_ART set-B injections of each cell):
               art_zero   arc flux x 0 through the identical render/inject path
               art_lowsn  lensed F146 AB U(27.5, 28.5) (expected AUC ~ 0.5)
               art_psfown rendered with the HOST cell's own empirical PSF instead of the partner's
  set A        v2's 50 held-out injections per cell (v2 Delta BIC known; development population, not a new one)
  nulls        MN hosts (v2 Delta BIC computed here with v2core.process) + v2's null_matched hosts (v2 score from file)
  host stamps  each HB host uninjected (paired and leak tests)

  python heldout_rerun.py --out DIR --cache S/v2work --data S/data --v2work S/v2work [--cells ...]
  python heldout_rerun.py --l013749 --out DIR --cache S/v2work --S S
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import special

import stamps as ST
V, IJ = ST.V, ST.IJ
sys.path.insert(0, str(ST.HERE.parent))

HELD = ["054m53x61y59", "054m53x61y61", "054m53x62y57", "054m53x63y58"]
SEED_B = 20261219
N_HB, N_MN, N_PER_HOST, N_ART = 10, 20, 4, 15
ARTS = ("art_zero", "art_lowsn", "art_psfown")
POP_B = {"sersic_n": [0.5, 3.0], "re_src_as_loguniform": [0.03, 0.40], "q_src": [0.3, 1.0], "n_clumps": [0, 2],
         "clump_frac_total": [0.05, 0.3], "sed": "L003345 arc SED x lambda^(-tilt) power law, tilt ~ N(0.2, 0.7)",
         "theta_e": "lognormal median 0.85 sigma_ln 0.4 truncated 0.3-2.5 (inject_v3.draw_theta_real)",
         "mag_f146": [21.5, 25.0], "low_sn_mag_f146": [27.5, 28.5], "seed": "SEED_B + cell index, SEED_B = %d" % SEED_B}


def draw_b(rng, host_q, host_phi):
    import inject_v3 as I3
    te = I3.draw_theta_real(rng)
    p = IJ.draw_params(rng, te, host_q, host_phi)            # lens (q, PA, shear) and source offset as v2/v3
    p["sersic_n"] = float(rng.uniform(*POP_B["sersic_n"]))
    p["re_src"] = float(np.exp(rng.uniform(*np.log(POP_B["re_src_as_loguniform"]))))
    p["q_src"] = float(rng.uniform(*POP_B["q_src"]))
    ncl = int(rng.integers(0, 3))
    fcl = rng.uniform(*POP_B["clump_frac_total"]) if ncl else 0.0
    p["clumps"] = [{"dx": float(rng.normal(0, p["re_src"])), "dy": float(rng.normal(0, p["re_src"])),
                    "sig": float(rng.uniform(0.015, 0.04)), "frac": float(fcl / ncl)} for _ in range(ncl)]
    p["mag_f146"] = float(rng.uniform(*POP_B["mag_f146"]))
    p["mag_low"] = float(rng.uniform(*POP_B["low_sn_mag_f146"]))
    t = float(rng.normal(0.2, 0.7))
    p["sed_tilt"] = t
    p["sed"] = {b: I3.ARC_SED_L003345[b] * 10 ** (0.4 * 2.5 * t * np.log10(IJ.LC_PIVOT[b] / 1.46)) for b in V.BANDS}
    return p


def render_b(shape, cx, cy, p, psfs, bands, mag, os_=4):
    """inject_v2.render with a Sersic(n) source and a per-band SED; per-band totals set from mag (F146) x SED."""
    from scipy import fft as sfft
    ny, nx = shape
    g = (np.arange(ny * os_) + 0.5) / os_ - 0.5
    X = np.broadcast_to((g[None, :] - cx) * V.PIX, (len(g), len(g)))
    Y = np.broadcast_to((g[:, None] - cy) * V.PIX, (len(g), len(g)))
    ax, ay = V.LM.sie_alpha(X, Y, p["theta_e"], p["qm"], p["phim"])
    sx = X - ax - (p["g1"] * X + p["g2"] * Y)
    sy = Y - ay - (p["g2"] * X - p["g1"] * Y)
    r = V._ell_r(sx, sy, p["bx"], p["by"], p["q_src"], p["phi_src"])
    n = p["sersic_n"]
    bn = V.sersic_bn(n)
    base = np.exp(-bn * ((r / p["re_src"]) ** (1.0 / n) - 1.0))
    fb = 2 * np.pi * n * p["re_src"] ** 2 * p["q_src"] * np.exp(bn) * special.gamma(2 * n) / bn ** (2 * n)
    img = (1 - sum(c["frac"] for c in p["clumps"])) * base / fb
    for c in p["clumps"]:
        rr2 = (sx - p["bx"] - c["dx"]) ** 2 + (sy - p["by"] - c["dy"]) ** 2
        img = img + c["frac"] * np.exp(-0.5 * rr2 / c["sig"] ** 2) / (2 * np.pi * c["sig"] ** 2)
    img = img.reshape(ny, os_, nx, os_).mean(axis=(1, 3))
    tot146 = V.C.lc.mag_to_mjysr_sum(mag, V.PIX)
    out = {}
    for b in bands:
        k = psfs[b]
        sh = tuple(sfft.next_fast_len(s + k.shape[0] - 1, real=True) for s in shape)
        conv = sfft.irfft2(sfft.rfft2(img, sh) * sfft.rfft2(k, sh), sh)
        o = k.shape[0] // 2
        conv = conv[o:o + ny, o:o + nx]
        out[b] = conv / max(conv.sum(), 1e-30) * tot146 * p["sed"][b]
    return out


def gauss_like(psfs):
    return {b: V.gauss_psf(V.psf_fwhm(k)) for b, k in psfs.items()}


def host_info(ctx, i):
    return {"label": int(ctx.cat["label"][i]), "x": float(ctx.cat["x_centroid"][i]), "y": float(ctx.cat["y_centroid"][i]),
            "mag_f146": float(ctx.cat["kron_abmag"][i]), "colour": float(IJ.core_colour(ctx, i))}


def run_cell(ci, cell, a):
    outf = Path(a.out) / ("%s.npz" % cell)
    if outf.exists():
        print(cell, "done already", flush=True)
        return
    t0 = time.time()
    ctx = V.CellContext(a.data, cell, cache_dir=a.cache)
    print(cell, "loaded %.0f s" % (time.time() - t0), flush=True)
    pm = V.C.measure_psf(ctx.cell, ctx.cat, {**ctx.cell.img, "stack": ctx.cell.stack})
    sig1 = {b: (v["fwhm_as"] or 0.25) / 2.355 / ctx.cell.pix for b, v in pm.items()}
    cuts = json.loads((ST.EXP / "calibration" / "cuts.json").read_text())["cuts"]
    v2recs = [json.loads(l) for l in (Path(a.v2work) / ("heldout_%s.jsonl" % cell)).read_text().splitlines() if l.strip()]
    v2null_labels = {r["host"]["label"] for r in v2recs if r["type"] == "null_matched"}
    pool, _ = IJ.matched_hosts(ctx)
    pool = [int(i) for i in pool if int(ctx.cat["label"][i]) not in v2null_labels]
    rng = np.random.default_rng(SEED_B + ci)
    pick = rng.permutation(len(pool))
    hb = [pool[j] for j in pick[:N_HB]]
    mn = [pool[j] for j in pick[N_HB:N_HB + N_MN]]
    partner, pname = IJ.partner_psf(ctx, a.cache)
    items = []
    for i in hb:
        h = host_info(ctx, i)
        items.append(dict(h, key="host:%d" % h["label"], type="ho_host"))
        hq = 1.0 - float(ctx.cat["ellipticity"][i]) if np.isfinite(ctx.cat["ellipticity"][i]) else 0.8
        hphi = np.radians(float(ctx.cat["orientation_pix"][i])) if np.isfinite(ctx.cat["orientation_pix"][i]) else 0.0
        for k in range(N_PER_HOST):
            items.append(dict(h, key="hoinj:%d:%d" % (h["label"], k), type="ho_inj", truth=draw_b(rng, hq, hphi)))
    first = [it for it in items if it["type"] == "ho_inj"][:N_ART]
    for it in first:
        for t in ARTS:
            items.append(dict(it, key=it["key"].replace("hoinj", t), type=t))
    for i in mn:
        h = host_info(ctx, i)
        items.append(dict(h, key="mnull:%d" % h["label"], type="m_null", run_v2=True))
    lab2i = {int(l): j for j, l in enumerate(ctx.cat["label"])}
    if a.smoke:
        items = items[:3] + [it for it in items if it["type"] in ARTS][:3] + [it for it in items if it["type"] == "m_null"][:1]
        v2recs = [r for r in v2recs if r["type"] == "null_matched"][:1] + [r for r in v2recs if r["type"] == "inj"][:1]
    for r in v2recs:
        if r["type"] == "null_matched":
            h = host_info(ctx, lab2i[r["host"]["label"]])
            items.append(dict(h, key=r["key"], type="v2_null_m", v2_score=r["res"].get("score")))
        elif r["type"] == "inj":
            h = host_info(ctx, lab2i[r["host"]["label"]])
            items.append(dict(h, key=r["key"], type="v2_inj", v2_score=r["res"].get("score"), truth_v2=r["truth"]))
    arrs = {"res": [], "err": [], "host": [], "valid": [], "ext": []}
    metas = []
    gpsf = gauss_like(partner)
    for it in items:
        inject = None
        c, cen = ctx.cell.cutout(ctx.cell.img["f146"], it["x"], it["y"], V.HALF)
        if c is None:
            continue
        p = it.get("truth")
        t = it["type"]
        if t == "ho_inj":
            inject = render_b(c.shape, cen[0], cen[1], p, partner, ctx.bands, p["mag_f146"])
        elif t == "art_zero":
            inject = {b: 0.0 * v for b, v in render_b(c.shape, cen[0], cen[1], p, partner, ctx.bands, p["mag_f146"]).items()}
        elif t == "art_lowsn":
            inject = render_b(c.shape, cen[0], cen[1], p, partner, ctx.bands, p["mag_low"])
        elif t == "art_psfown":
            inject = render_b(c.shape, cen[0], cen[1], p, ctx.psf, ctx.bands, p["mag_f146"])
        elif t == "art_psfgau":
            inject = render_b(c.shape, cen[0], cen[1], p, gpsf, ctx.bands, p["mag_f146"])
        elif t == "v2_inj":
            inject = IJ.render(c.shape, cen[0], cen[1], it["truth_v2"], partner, ctx.bands)
        st, meta = ST.residual_stamp(ctx, it["x"], it["y"], inject)
        if st is None:
            print(it["key"], "skip", meta, flush=True)
            continue
        inj1 = None
        if inject is not None:
            inj1 = dict(inject)
            inj1["stack"] = ST.stack_inject(inject, ctx, it["x"], it["y"])
        meta["v1"] = ST.v1_score(ctx, it["x"], it["y"], inj1, cuts, sig1)
        if it.get("run_v2"):
            t1 = time.time()
            r2 = V.process(ctx, it["x"], it["y"])
            it["v2_score"] = r2.get("score")
            meta["v2_seconds"] = time.time() - t1
        for k in arrs:
            arrs[k].append(st[k])
        rec = {k: v for k, v in it.items() if k not in ("truth_v2",)}
        if "truth_v2" in it:
            rec["theta_e_v2"] = it["truth_v2"]["theta_e"]
        metas.append(dict(rec, **meta, cell=cell, psf_partner=pname))
        print(it["key"], t, "%.1fs" % meta["fit_seconds"], "v2", it.get("v2_score"), flush=True)
    np.savez(outf, **{k: np.array(v) for k, v in arrs.items()})
    (Path(a.out) / ("%s.json" % cell)).write_text(json.dumps(metas, default=float))
    del ctx


def run_l013749(a):
    """L013749 on the wide err cutout (v2/score_wide.WideContext, read-only) with the own-cell 61y64 PSF, exactly as
    review_records/bar_validation/run_bar.py does it."""
    import score_wide as SW
    S = Path(a.S)
    cat = V.C.load_catalogue(str(S / "dl_hostcheck/r01061_p_v01001001007001_054m53x61y64_f146_cat.parquet"))
    ctx = SW.WideContext(str(S / "bright_cutouts/wide/054m53x61y64_2_wide.npz"), cat, 2, a.cache)
    z = np.load(S / "v2work/psf_054m53x61y64.npz")
    for b in list(ctx.psf):
        if b in z.files:
            ctx.psf[b] = z[b].astype(np.float64)
            ctx.psf_info[b] = {"kind": "own-cell empirical (psf_054m53x61y64.npz)", "fwhm_as": V.psf_fwhm(ctx.psf[b])}
    st, meta = ST.residual_stamp(ctx, ctx.x, ctx.y)
    meta.update(key="EUCL-DR1-L013749:wide_ownpsf", type="known", cell="054m53x61y64_wide", verified=False,
                source="wide err cutout + own-cell empirical PSF", v2_score=None, v1={"max_sn_int": 0.0})
    np.savez(Path(a.out) / "054m53x61y64_wide.npz", **{k: np.array([v]) for k, v in st.items()})
    (Path(a.out) / "054m53x61y64_wide.json").write_text(json.dumps([meta], default=float))
    print("L013749 wide own-PSF stamp", meta["fit_seconds"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--data")
    ap.add_argument("--v2work")
    ap.add_argument("--S")
    ap.add_argument("--cells", nargs="*", default=HELD)
    ap.add_argument("--l013749", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "population_B.json").write_text(json.dumps(POP_B, indent=1))
    if a.l013749:
        run_l013749(a)
        return
    for ci, cell in enumerate(HELD):
        if cell in a.cells:
            run_cell(ci, cell, a)


if __name__ == "__main__":
    main()
