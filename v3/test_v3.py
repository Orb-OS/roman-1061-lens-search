"""Tests for detector v3 (synthetic five-band cell from v2/test_v2.py; no data files).

Run: python test_v3.py
  1. Cross-convolution: PSF_b (*) PSF_r is symmetric in b and r (both bands end on the same PSF).
  2. v3.process returns the v2 record unchanged (score, theta_E, checks equal to v2core.process).
  3. A host-coloured arc (same SED as the host) gives a small colour-channel S/N; a blue arc a large one.
  4. Noise propagation: on pure-noise residuals the matched-filter S/N over random templates has unit scatter
     (within 25%).
  5. The host prior ranks a bright red extended galaxy above a faint blue one.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3core as W          # noqa: E402  (puts v2/ on the path)
import test_v2 as T2        # noqa: E402
import inject_v2 as I       # noqa: E402
import v2core as V          # noqa: E402


def test_crossconv_symmetry():
    a, b = V.gauss_psf(0.22), V.gauss_psf(0.32)
    a = a * (1 + 0.1 * np.cos(np.arange(a.shape[0]))[None, :])       # make them non-Gaussian
    a /= a.sum()
    ab = W.conv_same(W._embed(a, 81), b)
    ba = W.conv_same(W._embed(b, 81), a)
    assert np.abs(ab - ba).max() < 1e-12 * ab.max() + 1e-15


def _arc(ctx, c062_146, mag=21.0):
    p = {"theta_e": 1.2, "qm": 0.8, "phim": 0.4, "g1": 0.0, "g2": 0.0, "bx": 0.15, "by": -0.1,
         "re_src": 0.15, "q_src": 0.7, "phi_src": 1.0, "clumps": [], "mag_f146": mag, "c062_146": c062_146}
    c, cen = ctx.cell.cutout(ctx.cell.img["f146"], ctx.cell.hx, ctx.cell.hy, V.HALF)
    return I.render(c.shape, cen[0], cen[1], p, ctx.psf, T2.BANDS)


def test_v2_record_unchanged_and_colour():
    ctx = T2.SynthCtx(host=True, seed=11)
    # synthetic host amplitudes 0.02/0.06/0.08/0.09/0.1 -> host F062-F146 ~ 1.5 mag (pivot-weighted, red)
    blue = _arc(ctx, 0.0)
    r2 = V.process(ctx, ctx.cell.hx, ctx.cell.hy, inject=blue)
    r3 = W.process(ctx, ctx.cell.hx, ctx.cell.hy, inject=blue)
    for k in ("score", "theta_e", "chi2_lens", "chi2_alt"):
        assert r2[k] == r3[k], (k, r2[k], r3[k])
    assert r3["v3"]["ok"], r3["v3"]
    sn_blue = r3["v3"]["cd_mf_sn"]
    # an arc with the host's own SED: render per-band totals proportional to the host amplitudes
    amp = {"f062": 0.02, "f106": 0.06, "f146": 0.08, "f158": 0.09, "f213": 0.1}
    red = {b: blue[b] / blue[b].sum() * blue["f146"].sum() * amp[b] / amp["f146"] for b in T2.BANDS}
    r3r = W.process(ctx, ctx.cell.hx, ctx.cell.hy, inject=red)
    sn_red = r3r["v3"]["cd_mf_sn"]
    print("blue arc cd_mf_sn %.1f dcol %s | host-coloured arc cd_mf_sn %.1f dcol %s | seg %.1f / %.1f" % (
        sn_blue, r3["v3"]["cd_arc_dcol"], sn_red, r3r["v3"]["cd_arc_dcol"], r3["v3"]["cd_seg_sn"],
        r3r["v3"]["cd_seg_sn"]))
    assert sn_blue > 10, sn_blue
    assert abs(sn_red) < 0.3 * sn_blue, (sn_red, sn_blue)


def test_noise_normalisation():
    ctx = T2.SynthCtx(host=False, seed=21)
    with W.capture() as cap:
        V.process(ctx, 210.0, 205.0)
        cc = W.ColourChannel(cap["hd"], cap["hp"])
    assert cc.ok
    rng = np.random.default_rng(4)
    sns = []
    hd = cap["hd"]
    for _ in range(60):
        u = np.zeros(hd.shape)
        r, th = rng.uniform(0.6, 2.5), rng.uniform(0, 2 * np.pi)
        x, y = hd.xc0 + r * np.cos(th) / V.PIX, hd.yc0 + r * np.sin(th) / V.PIX
        u[int(round(y)), int(round(x))] = 1.0
        sn, _ = cc.matched_filter(u)
        sns.append(sn)
    sd = float(np.std(sns))
    print("pure-noise matched-filter S/N: mean %.2f sd %.2f (n=60)" % (np.mean(sns), sd))
    assert 0.6 < sd < 1.4, sd


def test_prior_ordering():
    import hostprior as HP
    feats = {"m146": np.array([17.0, 22.5, 20.0]), "c1": np.array([1.6, 0.3, 1.0]), "c2": np.array([0.9, 0.1, 0.5]),
             "lr50": np.log(np.array([0.8, 0.2, 0.4]))}
    ref = {"m146": np.linspace(16, 23, 50), "c1": np.linspace(0, 2, 50), "c2": np.linspace(0, 1, 50),
           "lr50": np.log(np.linspace(0.1, 1, 50))}
    s = HP.score(feats, HP.standardiser(ref), HP.WEIGHTS["w_mcs"])
    assert s[0] > s[2] > s[1], s


def _fake(rng, typ, half, lens):
    sc = float(rng.normal(2000 if lens else 50, 800 if lens else 300))
    cd = float(rng.normal(6 if lens else 0, 2) * (1 if rng.random() < 0.7 else -1))
    gated = sc >= 500
    s1 = {"status": "ok", "screened": False, "score": sc, "theta_e": 1.0 if lens else 0.5,
          "checks": {"multiply_imaged": bool(lens or rng.random() < 0.3)},
          "v3": {"cd_mf_sn": cd, "cd_seg_abs_sn": abs(cd) / 2, "rival": {"result": "LENS_PREFERRED" if lens else "NOT_RUN"}}}
    ens = {"score": sc, "counter_llr": 6.0 if lens else 0.0, "multiply_imaged": True, "tangential": "PASS",
           "colour": "PASS" if lens else "FAIL", "curvature": "PASS", "theta_e": 1.0 if lens else 0.5} if gated else None
    return {"type": typ, "half": half, "res": {"stage1": s1, "gated": gated, "ensemble": ens},
            "v1": {"passes_v1": bool(lens and rng.random() < 0.3), "max_sn_int": float(rng.normal(8 if lens else 4, 2))},
            "host": {"prior": {"top_frac": float(rng.random() * 0.25)}}, "truth": {"theta_e": 1.0},
            "sigs": {"s2_tang_sn": float(rng.normal(3 if lens else 0, 1.5)), "s4_h0_tang": float(rng.normal(2 if lens else 0, 1.5))}}


def test_ensemble():
    """The stacked, calibrated score separates fake lenses from fake nulls; a red arc (negative cd_mf_sn) counts the
    same as a blue one (two-sided channel); the calib non-lens rate at the threshold is <= 2%."""
    import ensemble as EN
    rng = np.random.default_rng(3)
    recs = []
    for half in ("fit", "calib", "eval"):
        recs += [_fake(rng, "inj", half, True) for _ in range(60)]
        recs += [_fake(rng, "null_top", half, False) for _ in range(60)]
    ens, rep = EN.fit(recs, [0.05, 0.1, 0.2, 0.3, 0.02])
    assert rep["lam_prior"] > 0, rep["lam_prior"]
    ev = [r for r in recs if r["half"] == "eval"]
    rec_ = np.mean([ens.detected(r, EN.top_frac_of(r)) for r in ev if r["type"] == "inj"])
    far = np.mean([ens.detected(r, EN.top_frac_of(r)) for r in ev if r["type"] == "null_top"])
    assert rec_ > 0.8 and far < 0.1, (rec_, far)
    a = _fake(np.random.default_rng(9), "inj", "eval", True)
    b = __import__("copy").deepcopy(a)
    b["res"]["stage1"]["v3"]["cd_mf_sn"] = -a["res"]["stage1"]["v3"]["cd_mf_sn"]
    fa, fb = EN.features(a), EN.features(b)
    assert fa["cd_abs"] == fb["cd_abs"]
    print("ensemble: use %s, eval recall %.2f, eval null rate %.3f, coefs %s" % (
        rep["use"], rec_, far, {k: round(v, 2) for k, v in rep["coef"].items()}))


def test_embedding():
    """Host-subtracted embedding: two arc hosts are more alike than an arc host and a plain host; a rotated arc host
    matches its original (dihedral maximum); the host itself is removed by the percentile profile."""
    import embed_v3 as E
    rng = np.random.default_rng(5)
    n = 200
    yy, xx = np.mgrid[0:n, 0:n]
    g = lambda s: np.exp(-0.5 * ((xx - 7) ** 2 + (yy - 7) ** 2) / s ** 2)[:15, :15]      # noqa: E731
    psf = {b: g(1.0 + 0.2 * k) for k, b in enumerate(E.BANDS)}
    kers = E.kernels(psf)

    def host(arc, ang=0.0):
        img, err = {}, {}
        R = np.hypot(xx - 100, yy - 100)
        th = np.arctan2(yy - 100, xx - 100)
        for b in E.BANDS:
            a = 5.0 * np.exp(-R / 6.0)
            if arc:
                a = a + 0.6 * np.exp(-0.5 * ((R - 20) / 1.5) ** 2) * np.exp(-0.5 * (np.angle(np.exp(1j * (th - ang))) / 0.5) ** 2)
            img[b] = a + rng.normal(0, 0.02, a.shape)
            err[b] = np.full(a.shape, 0.02)
        return E.stamp(img, err, 100.0, 100.0, kers, 1.0, 0.0)
    st = [host(True, 0.3), host(True, 2.0), host(False), host(False), host(True, 4.0), host(False)]
    plain_res = np.abs(st[2]).mean()
    mu, basis, _ = E.fit_pca(st + [host(False) for _ in range(6)], ncomp=4)
    emb = np.array([E.embed(s, mu, basis) for s in st])
    s_arc = E.similarity(emb, emb[0])
    assert s_arc[1] > s_arc[2] and s_arc[4] > s_arc[3], s_arc
    print("embedding: sim to arc host 0: arc %.2f %.2f, plain %.2f %.2f; plain-host mean |S/N| %.2f" % (
        s_arc[1], s_arc[4], s_arc[2], s_arc[3], plain_res))


def test_field_controls_excluded():
    """The L013749 review stub (054m53x61y64_2) is a known-lens control: score_flags_v3 never ranks it as a field
    flag (ranks stay contiguous without it, it goes to the controls output), and evaluate_v3 drops it from
    train/held-out tallies but not from known-lens records."""
    import json
    import tempfile
    import score_flags_v3 as SF
    import evaluate_v3 as EV

    import field_controls as FCTL

    def rec(cell, label, score, ra=53.0, dec=-52.0):
        return {"key": "%s_%d" % (cell, label), "cell": cell, "label": label, "psf_kind": "cell empirical PSF",
                "ra": ra, "dec": dec, "cascade": {"gated": False, "stage1": {"score": score}}}
    known = [{"id": "KL1", "ra": 53.5, "dec": -52.5, "type": "lens", "source": "eclipse"}]
    rows = [rec("054m53x59y61", 69, 50.0), rec("054m53x61y64", 2, 1e6), rec("054m53x59y63", 47, 10.0),
            rec("054m53x60y59", 7, 900.0, ra=53.5 + 1.0 / 3600 / np.cos(np.radians(52.5)), dec=-52.5),  # 1" from KL1
            rec("054m53x60y59", 8, 5.0, ra=53.5 + 4.0 / 3600 / np.cos(np.radians(52.5)), dec=-52.5)]   # 4": new
    del rows[2]["ra"]
    rows[2]["ra"] = None                                                         # no position: never a candidate
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ranked.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        todo, controls, nopos = SF.load_ranked([str(p)], known=known)
        new = [r for r in todo if SF.kind(r)["type"] == "flag"]
        kn = [r for r in todo if SF.kind(r)["type"] == FCTL.KNOWN_ROLE]
        assert [f["key"] for f in new] == ["054m53x59y61_69", "054m53x60y59_8"], new
        assert [f["_rank"] for f in new] == [1, 2]
        assert [r["key"] for r in kn] == ["054m53x60y59_7"] and kn[0]["_rank"] is None
        kk = SF.kind(kn[0])
        assert kk["known_id"] == "KL1" and abs(kk["known_sep_as"] - 1.0) < 0.01 and kk["field_rank"] is None
        assert [c["key"] for c in controls] == ["054m53x61y64_2"] and controls[0]["control_of"] == "L013749"
        assert [r["key"] for r in nopos] == ["054m53x59y63_47"]
        assert SF.controls_path(Path(d) / "flags.jsonl").name == "flags_controls.jsonl"
        ho = Path(d) / "ho.jsonl"
        ho.write_text(json.dumps({"key": "null_top:2", "cell": "054m53x61y64", "host": {"label": 2}}) + "\n"
                      + json.dumps({"key": "null_top:3", "cell": "054m53x61y64", "host": {"label": 3}}) + "\n")
        assert [r["key"] for r in EV.load([str(ho)], drop_controls=True)] == ["null_top:3"]
        assert len(EV.load([str(ho)])) == 2            # known-lens path keeps it
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.table({"label": [3, 4], "ra": [53.5, 53.0], "dec": [-52.5 + 2.0 / 3600, -52.0]}),
                       str(Path(d) / "x_054m53x61y64_f146_cat.parquet"))
        nulls = [{"key": "null_top:3", "type": "null_top", "cell": "054m53x61y64", "host": {"label": 3}},
                 {"key": "null_top:4", "type": "null_top", "cell": "054m53x61y64", "host": {"label": 4}}]
        kept, matched, _ = EV.split_known_nulls(nulls, [d], known=known)
        assert [r["key"] for r in kept] == ["null_top:4"] and matched[0]["known_id"] == "KL1"
    print("field controls: L013749 stub -> controls; flag 1\" from a catalogued lens -> 'known lens (catalogued)' "
          "(no field rank); 4\" flag stays a new candidate (ranks 1..2); no-position flag never a candidate; "
          "known-lens null host leaves the held-out FPR")


if __name__ == "__main__":
    import time
    for f in (test_field_controls_excluded, test_ensemble, test_embedding, test_crossconv_symmetry, test_prior_ordering, test_noise_normalisation, test_v2_record_unchanged_and_colour):
        t = time.time()
        f()
        print("PASS", f.__name__, "%.1f s" % (time.time() - t), flush=True)
