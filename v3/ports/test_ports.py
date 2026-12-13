"""Tests for the four ported techniques (v3/ports). No data files needed except where marked (skipped if absent).

Run: python test_ports.py          (pytest is not installed in the scratch venv; also pytest-compatible)
"""
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP / "v2"))
import crossconv as XC   # noqa: E402
import dust as DU        # noqa: E402
import parity as PA      # noqa: E402
import rival as RV       # noqa: E402
import sector_host as SH  # noqa: E402
import core_cross as CC   # noqa: E402

PIX = 0.0549835
S_PSF = "<HOME>/AppData/Local/Temp/claude/s/034032520600/scratchpad/phys_emp/psf_054m53x63y64.npz"


def gpsf(fwhm_as, half=20):
    s = fwhm_as / 2.355 / PIX
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    g = np.exp(-0.5 * (xx ** 2 + yy ** 2) / s ** 2)
    return g / g.sum()


def winged_psf(core_fwhm, wing_fwhm, wing_frac, half=20):
    return (1 - wing_frac) * gpsf(core_fwhm, half) + wing_frac * gpsf(wing_fwhm, half)


def ap_sum(img, x, y, r_as):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    return img[np.hypot(xx - x, yy - y) * PIX <= r_as].sum()


# ------------------------------------------------------------------------------------------- crossconv
def test_crossconv_point_source_colour_exact():
    """A point source with true flux ratio 0.4 observed through two different (winged) PSFs: after cross-convolution
    the aperture ratio equals 0.4 at every radius; without matching it does not."""
    pa = winged_psf(0.22, 0.6, 0.25)
    pb = winged_psf(0.32, 0.9, 0.35)
    n = 121
    a = np.zeros((n, n))
    b = np.zeros((n, n))
    a[60, 60] = 0.4
    b[60, 60] = 1.0
    A, B = XC.conv_same(a, pa), XC.conv_same(b, pb)
    A2, B2, valid = XC.cross_convolve(A, B, pa, pb)
    for r in (0.1, 0.2, 0.35):
        assert abs(ap_sum(A2, 60, 60, r) / ap_sum(B2, 60, 60, r) - 0.4) < 1e-9
    assert abs(ap_sum(A, 60, 60, 0.2) / ap_sum(B, 60, 60, 0.2) - 0.4) > 0.02      # unmatched is biased
    assert valid[60, 60] and not valid[0, 0]


def test_crossconv_beats_gaussian_homogenisation():
    """Gaussian homogenisation (phys method: blur A by sqrt(sA^2-sB^2) from moment FWHMs) leaves a colour error on a
    winged PSF; cross-convolution does not."""
    pa = winged_psf(0.20, 0.7, 0.3)
    pb = winged_psf(0.30, 0.9, 0.3)
    n = 121
    d = np.zeros((n, n))
    d[60, 60] = 1.0
    A, B = XC.conv_same(d, pa), XC.conv_same(d, pb)

    def mom_sig(k):
        h = k.shape[0] // 2
        yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
        w = k * (np.hypot(xx, yy) <= 7)
        return np.sqrt((w * (xx ** 2 + yy ** 2)).sum() / w.sum() / 2)
    from scipy import ndimage
    Ag = ndimage.gaussian_filter(A, np.sqrt(max(mom_sig(pb) ** 2 - mom_sig(pa) ** 2, 0)))
    gerr = abs(ap_sum(Ag, 60, 60, 0.2) / ap_sum(B, 60, 60, 0.2) - 1)
    A2, B2, _ = XC.cross_convolve(A, B, pa, pb)
    xerr = abs(ap_sum(A2, 60, 60, 0.2) / ap_sum(B2, 60, 60, 0.2) - 1)
    assert xerr < 1e-9 and gerr > 0.01, (xerr, gerr)


def test_crossconv_real_psfs_match():
    """Real empirical PSFs (phys_emp/psf_check.py output; skipped if absent): the matched kernels are identical and
    the held-out-style check reports ~0 difference."""
    if not os.path.exists(S_PSF):
        print("  skip: no", S_PSF)
        return
    z = np.load(S_PSF)
    for a, b in (("f062", "f146"), ("f106", "f213"), ("f062", "f213"), ("f106", "f158")):
        r = XC.match_check([z[a]], [z[b]], z[a], z[b], PIX)
        assert abs(r["diff"]) < 1e-9, r
        ea = XC.ee_fractions(z[a], PIX)[1]
        eb = XC.ee_fractions(z[b], PIX)[1]
        assert abs(ea - eb) > 0.05                            # the raw PSFs genuinely differ


# ------------------------------------------------------------------------------------------- dust
def test_dust_reproduces_lane():
    """Lane (SVO curves): median F062-F158 excess -> A_V 0.19, forecast F106-F213 0.107. Top-hats within 0.02 / 0.01."""
    r = DU.dust_check(0.198, ("f062", "f158"), 0.64, ("f106", "f213"), 0.097, interval2=(0.0, 0.2))
    assert abs(r["av"] - 0.19) < 0.02, r
    assert abs(r["forecast2"] - 0.107) < 0.01, r
    assert r["result"] == "DUST_COMPATIBLE"


def test_dust_rules():
    assert DU.dust_check(-0.1, ("f062", "f158"), 0.6)["result"] == "NOT_REDDER"
    assert DU.dust_check(0.2, ("f062", "f158"), 0.6)["result"] == "NO_SECOND_PAIR"
    # second pair far bluer than a screen allows -> inconsistent
    r = DU.dust_check(0.3, ("f062", "f158"), 0.6, ("f106", "f213"), -0.2, err2=0.03)
    assert r["result"] == "DUST_INCONSISTENT", r
    # monotonic: more dust, redder
    c = [DU.screen_colour(("f062", "f213"), av, 0.5) for av in (0.0, 0.2, 0.5, 1.0)]
    assert c[0] == 0.0 and all(np.diff(c) > 0)


# ------------------------------------------------------------------------------------------- parity
def sis_alpha(te):
    def f(X, Y):
        r = np.hypot(X, Y) + 1e-12
        return te * X / r, te * Y / r
    return f


def _render(X, Y, alpha, src):
    ax, ay = alpha(X, Y)
    return src(X - ax, Y - ay)


def test_mirror_conserves_flux_centroid():
    yy, xx = np.mgrid[0:61, 0:61].astype(float)
    img = np.exp(-0.5 * (((xx - 30) / 6) ** 2 + ((yy - 30) / 2) ** 2)) + 0.6 * np.exp(-0.5 * (((xx - 36) ** 2 + (yy - 33) ** 2) / 2.0))
    m = PA.mirror_template(img)
    s0, x0, y0, _ = PA.moments(img)
    s1, x1, y1, _ = PA.moments(m)
    assert abs(s1 / s0 - 1) < 1e-9 and abs(x1 - x0) < 0.05 and abs(y1 - y0) < 0.05
    assert np.corrcoef(img.ravel(), m.ravel())[0, 1] < 0.99          # asymmetric shape: mirror differs
    mm = PA.mirror_template(m)
    assert np.abs(mm - img).max() < 0.05 * img.max()


def test_forecast_counter_image_sis():
    """SIS theta_E 1", compact source at beta 0.3": the counter-image forecast from the arc alone has the true
    counter-image's position and (to 25%) flux."""
    n = 101
    yy, xx = np.mgrid[0:n, 0:n]
    X, Y = (xx - 50) * PIX, (yy - 50) * PIX
    al = sis_alpha(1.0)

    def src(bx, by):
        return np.exp(-0.5 * ((bx - 0.3) ** 2 + (by - 0.05) ** 2) / 0.06 ** 2)
    img = _render(X, Y, al, src)
    arc = X > 0
    counter = (X < 0) & (np.hypot(X, Y) > 0.3)
    di, _ = PA.forecast_from_arc(img * arc, arc, X, Y, al, counter, src_sigma_as=0.05)
    true = img * counter
    assert np.corrcoef(di[counter], true[counter])[0, 1] > 0.9
    assert abs(di.sum() / true.sum() - 1) < 0.25, di.sum() / true.sum()


def test_parity_gate():
    """Unresolved compact counter-image -> UNRESOLVABLE (their finding); a large, bright, asymmetric one in low
    noise -> the gate opens and favours the injected handedness."""
    rng = np.random.default_rng(3)
    n = 41
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    mask = np.hypot(xx - 20, yy - 20) < 14
    psf = gpsf(0.25)
    blocks = [rng.normal(0, 1.0, (n, n)) for _ in range(60)]
    small = np.exp(-0.5 * ((xx - 20) ** 2 + (yy - 20) ** 2) / 1.0)
    small[20, 22] += 0.5
    r = PA.parity_test(PA._conv(small, psf) * 3 + blocks[0], 1.0, small * 3, mask, blocks[1:])
    assert r["result"] == "UNRESOLVABLE", r
    big = (np.exp(-0.5 * (((xx - 20) / 7) ** 2 + ((yy - 20) / 2.5) ** 2))
           + 1.2 * np.exp(-0.5 * ((xx - 25) ** 2 + (yy - 23.5) ** 2) / 2.0))
    big *= 40
    data = PA._conv(big, psf) + 0.2 * blocks[0]
    r2 = PA.parity_test(data, 0.2, big, mask, [0.2 * b for b in blocks[1:]], psf=psf)
    assert r2["result"] == "DIRECT_FAVOURED", r2
    mir = PA.mirror_template(big)
    r3 = PA.parity_test(PA._conv(mir, psf) + 0.2 * blocks[0], 0.2, big, mask, [0.2 * b for b in blocks[1:]], psf=psf)
    assert r3["result"] == "MIRROR_FAVOURED", r3


# ------------------------------------------------------------------------------------------- rival
def test_rival_rule():
    assert RV.gate_scores(5.0, 3.0) == "LENS_PREFERRED"
    assert RV.gate_scores(5.0, 0.0) == "RING_PREFERRED"            # a tie with the ring rejects
    assert RV.gate_scores(-1.0, 3.0) == "BLEND_PREFERRED"
    assert RV.gate_scores(-1.0, -4.0) == "RING_PREFERRED"
    assert RV.DK_RING == 6


def test_ring_template():
    yy, xx = np.mgrid[0:101, 0:101]
    X, Y = (xx - 50) * PIX, (yy - 50) * PIX
    t = RV.ring_template(X, Y, 0.0, 0.0, [1.0, np.log(0.08), 1.0, 0.0, 0.0, 0.0])
    assert abs(t.sum() - 1) < 1e-12
    r = np.hypot(X, Y)
    assert abs((t * r).sum() - 1.0) < 0.02                            # flux-weighted radius = r0
    tl = RV.ring_template(X, Y, 0.0, 0.0, [1.0, np.log(0.08), 1.0, 0.0, 0.9, 0.0])
    assert tl[X > 0].sum() > 3 * tl[X < 0].sum()                      # lopsided toward theta_m = 0 (+x)


def _ring_stamps(ctx, r0=1.0, mag=21.0):
    import v2core as V
    c, cen = ctx.cell.cutout(ctx.cell.img["f146"], ctx.cell.hx, ctx.cell.hy, V.HALF)
    n = c.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    X, Y = (xx - cen[0]) * PIX, (yy - cen[1]) * PIX
    u = RV.ring_template(X, Y, 0.0, 0.0, [r0, np.log(0.07), 0.9, 0.3, 0.7, 0.5])
    tot = 10 ** (-0.4 * (mag - 8.9)) / 1e6 / (PIX / 206265) ** 2      # Jy -> MJy/sr per pixel sum
    out = {}
    for b in V.BANDS:
        out[b] = V.Conv({b: ctx.psf[b]}, u.shape)(u * tot, b)
    return out


def test_rival_ring_injection():
    """Integration on v2's synthetic cell (test_v2.SynthCtx): an injected lopsided ring with no lensing is not
    accepted as a lens, and the ring fit recovers r0 within 0.1"."""
    import test_v2 as T2
    ctx = T2.SynthCtx(host=True, seed=11)
    st = _ring_stamps(ctx, r0=1.0)
    import v2core as V
    hd = V.HostData(ctx, ctx.cell.hx, ctx.cell.hy, st)
    hp, him, hres, snr = V.stage_host(hd)
    segs = V.segments(hd, hres, snr, him["host"])
    assert segs and segs[0]["sn"] >= V.SCREEN_SN
    fit, hmods = V.fit_pair(hd, hp, him, segs, tuple(V.BANDS), polish_nfev=8)
    rg = RV.fit_ring(hd, hp, him, segs, tuple(V.BANDS), hmods, polish_nfev=8)
    L, A = fit["lens"], fit["alt"]
    ne = L["n_eff"]
    nu = max(1.0, A["chi2"] / max(ne - 10 - 2 - 4 * len(V.BANDS), 1.0))
    rec = dict(score=(A["chi2"] - L["chi2"]) / nu - 7 * np.log(ne), chi2_lens=L["chi2"], n_eff=ne, chi2nu_alt=nu)
    g = RV.gate(rec, rg["chi2"])
    print("  ring injection:", g["result"], "dBIC blend %.1f ring %.1f" % (g["dBIC_blend_minus_lens"],
                                                                         g["dBIC_ring_minus_lens"]),
          "r0 %.3f" % rg["params"]["r0"])
    assert abs(rg["params"]["r0"] - 1.0) < 0.1, rg["params"]
    assert g["result"] != "LENS_PREFERRED", g


def test_rival_lens_injection_survives():
    """Integration (slow, ~3 min): v2's own synthetic lens (test_v2.lens_stamps, theta_E 1.5") is not lost to the ring
    or blend rivals (their 2/71 loss mode)."""
    import test_v2 as T2
    import v2core as V
    ctx = T2.SynthCtx(host=True, seed=5)
    st = T2.lens_stamps(ctx, theta_e=1.5, mag=22.0)
    hd = V.HostData(ctx, ctx.cell.hx, ctx.cell.hy, st)
    hp, him, hres, snr = V.stage_host(hd)
    segs = V.segments(hd, hres, snr, him["host"])
    fit, hmods = V.fit_pair(hd, hp, him, segs, tuple(V.BANDS), polish_nfev=8)
    rg = RV.fit_ring(hd, hp, him, segs, tuple(V.BANDS), hmods, polish_nfev=8)
    L, A = fit["lens"], fit["alt"]
    ne = L["n_eff"]
    nu = max(1.0, A["chi2"] / max(ne - 10 - 2 - 4 * len(V.BANDS), 1.0))
    rec = dict(score=(A["chi2"] - L["chi2"]) / nu - 7 * np.log(ne), chi2_lens=L["chi2"], n_eff=ne, chi2nu_alt=nu)
    g = RV.gate(rec, rg["chi2"])
    print("  lens injection:", g["result"], "dBIC blend %.1f ring %.1f" % (g["dBIC_blend_minus_lens"],
                                                                         g["dBIC_ring_minus_lens"]))
    assert g["result"] == "LENS_PREFERRED", g


# ------------------------------------------------------------------------------------------- sector host
def _host_and_arc(n=145, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    c = (n - 1) / 2
    dx, dy = xx - c, yy - c
    r_ell = np.hypot(dx * np.cos(0.4) + dy * np.sin(0.4), (-dx * np.sin(0.4) + dy * np.cos(0.4)) / 0.7)
    host = 2.0 * np.exp(-7.67 * ((r_ell * PIX / 0.6) ** 0.25 - 1))
    R, TH = np.hypot(dx, dy) * PIX, np.arctan2(dy, dx)
    arc = 0.05 * np.exp(-0.5 * ((R - 1.0) / 0.07) ** 2) * np.exp(-0.5 * (np.angle(np.exp(1j * (TH - 0.8))) / 0.5) ** 2)
    noise = rng.normal(0, 0.002, (n, n))
    return host, arc, noise, c


def test_sector_host_retains_arc():
    """Sector-withheld host keeps >= 90% of an injected arc's light; v1's per-ring m<=8 model keeps less."""
    import lenscore as lc
    host, arc, noise, c = _host_and_arc()
    valid = np.ones(host.shape, bool)
    region = arc > 0.1 * arc.max()
    rmax = 4.0 / PIX
    r_base_s = SH.sector_host_model(host + noise, valid, c, c, rmax)[1]
    r_inj_s = SH.sector_host_model(host + noise + arc, valid, c, c, rmax)[1]
    r_base_v1 = lc.host_model(host + noise, valid, c, c, rmax)[1]
    r_inj_v1 = lc.host_model(host + noise + arc, valid, c, c, rmax)[1]
    ks = SH.retention(r_inj_s, r_base_s, arc, region)
    k1 = SH.retention(r_inj_v1, r_base_v1, arc, region)
    print("  retention sector %.3f  v1 %.3f" % (ks, k1))
    assert ks > 0.9 and ks > k1, (ks, k1)
    # KNOWN COST (recorded, not hidden): on this q = 0.7 de Vaucouleurs host the m <= 2 sector model leaves ~3x v1's
    # residual RMS at 1.0-3.5" (their HST test: 1.119 -> 1.135); m <= 4 matches v1. Bounded here so a regression shows.
    R = np.hypot(*np.mgrid[-c:c + 1, -c:c + 1]) * PIX
    ring = (R > 1.0) & (R < 3.5)
    s2, s1 = np.std(r_base_s[ring]), np.std(r_base_v1[ring])
    s4 = np.std(SH.sector_host_model(host + noise, valid, c, c, rmax, mmax=4)[1][ring])
    print("  untouched-host residual RMS (1-3.5\"): sector m<=2 %.4f, m<=4 %.4f, v1 %.4f" % (s2, s4, s1))
    assert s2 < 4 * s1 and s4 < 1.2 * s1, (s2, s4, s1)


# ------------------------------------------------------------------------------------------- core crossing
def test_core_cross():
    rng = np.random.default_rng(2)
    n = 201
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    gal = 5.0 * np.exp(-np.hypot(xx - 60, yy - 60) / 4.0)                 # extended core at (60, 60)
    star = np.zeros((n, n))
    star[140, 140] = 50.0
    star = gaussian_filter_np(star, 1.2)                                  # compact: fails the sector test
    img = gal + star + rng.normal(0, 0.01, (n, n))
    cores, _ = CC.core_list([img])
    assert any(abs(x - 60) <= 1 and abs(y - 60) <= 1 for x, y in cores), cores
    assert not any(abs(x - 140) <= 2 and abs(y - 140) <= 2 for x, y in cores), cores
    rows = [dict(path=[(50, 50), (70, 70)], id="crossing"), dict(path=[(100, 30), (120, 40)], id="clear"),
            dict(path=[(55, 70), (65, 80)], id="near_miss")]
    out = CC.rerank(rows, cores, radius_px=0.30 / PIX)
    assert [r["id"] for r in out] == ["clear", "near_miss", "crossing"], [(r["id"], r["crosses_core"]) for r in out]
    assert out[-1]["original_rank"] == 1 and len(out) == 3                 # demoted, never removed
    assert not CC.crosses_core([(50, 50), (70, 70)], cores, 5.0, exclude_xy=(60, 60))   # own host excluded
    p = CC.path_from_pixels([100, 100, 101, 102], [120, 121, 122, 123], 100, 100)
    assert len(p) >= 2


def gaussian_filter_np(a, s):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, s)


TESTS = [test_crossconv_point_source_colour_exact, test_crossconv_beats_gaussian_homogenisation,
         test_crossconv_real_psfs_match, test_dust_reproduces_lane, test_dust_rules, test_mirror_conserves_flux_centroid,
         test_forecast_counter_image_sis, test_parity_gate, test_rival_rule, test_ring_template, test_sector_host_retains_arc, test_core_cross,
         test_rival_ring_injection, test_rival_lens_injection_survives]

if __name__ == "__main__":
    fails = 0
    for f in TESTS:
        t = time.time()
        try:
            f()
            print("PASS", f.__name__, "%.1f s" % (time.time() - t), flush=True)
        except AssertionError as e:
            fails += 1
            print("FAIL", f.__name__, repr(e)[:400], flush=True)
    sys.exit(1 if fails else 0)
