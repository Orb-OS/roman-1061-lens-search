"""Tests for detector v2 (no data files needed: a synthetic five-band cell with Gaussian PSFs and white noise).

Run: python test_v2.py   (or pytest test_v2.py)
  1. SIE deflection: div(alpha) = 2 kappa; SIS limit |alpha| = theta_E; SIS image positions theta_E +/- beta.
  2. A bright injected lens (theta_E 1.5") on a Sersic host is detected and theta_E recovered within 10%.
  3. An empty-sky position is not detected.
  4. A fit is deterministic: the same input (fixed seed) gives identical results.
"""
import numpy as np

import inject_v2 as I
import v2core as V

BANDS = V.BANDS
FWHM = {"f062": 0.22, "f106": 0.23, "f146": 0.26, "f158": 0.27, "f213": 0.32, "stack": 0.25}
SIG = 0.003            # MJy/sr per pixel, white


class SynthCell:
    cutout = V.C.Cell.cutout

    def __init__(self, n=420, seed=1, host=True):
        rng = np.random.default_rng(seed)
        self.shape = (n, n)
        self.pix = V.PIX
        self.img, self.err = {}, {}
        yy, xx = np.mgrid[0:n, 0:n]
        self.hx, self.hy = n / 2 + 0.3, n / 2 - 0.2
        r = V._ell_r((xx - self.hx) * V.PIX, (yy - self.hy) * V.PIX, 0, 0, 0.75, 0.4)
        prof = np.exp(-V.sersic_bn(4) * ((r / 0.5) ** 0.25 - 1)) if host else 0 * r
        for b in BANDS:
            k = V.gauss_psf(FWHM[b])
            amp = {"f062": 0.02, "f106": 0.06, "f146": 0.08, "f158": 0.09, "f213": 0.1}[b]
            hostimg = V.Conv({b: k}, self.shape)(amp * prof, b) if host else 0
            self.img[b] = (hostimg + rng.normal(0, SIG, self.shape)).astype(np.float32)
            self.err[b] = np.full(self.shape, SIG, np.float32)
        w = sum(1 / self.err[b].astype(float) ** 2 for b in V.C.DETECT)
        self.stack = (sum(self.img[b] / self.err[b].astype(float) ** 2 for b in V.C.DETECT) / w).astype(np.float32)
        self.stack_err = (1 / np.sqrt(w)).astype(np.float32)


class SynthCtx:
    def __init__(self, host=True, seed=1):
        self.cell = SynthCell(seed=seed, host=host)
        self.name = "synthetic"
        self.bands = list(BANDS)
        self.psf = {b: V.gauss_psf(FWHM[b]) for b in list(BANDS) + ["stack"]}
        self.psf_info = {b: {"kind": "gaussian", "fwhm_as": FWHM[b]} for b in self.psf}
        rng = np.random.default_rng(7)
        self.noise = {b: {"s": 1.0, "f": 1.0, "sm_ratio": 1 / (2 * np.sqrt(np.pi))} for b in BANDS}
        self.noise["stack"] = {"s": 1.0, "f": 1.0, "sm_ratio": 1 / (2 * np.sqrt(np.pi))}
        del rng


def lens_stamps(ctx, theta_e=1.5, mag=21.5):
    p = {"theta_e": theta_e, "qm": 0.8, "phim": 0.4, "g1": 0.0, "g2": 0.0, "bx": 0.15, "by": -0.1,
         "re_src": 0.15, "q_src": 0.7, "phi_src": 1.0, "clumps": [], "mag_f146": mag, "c062_146": 0.8}
    c, cen = ctx.cell.cutout(ctx.cell.img["f146"], ctx.cell.hx, ctx.cell.hy, V.HALF)
    return I.render(c.shape, cen[0], cen[1], p, ctx.psf, BANDS)


def _inj_signal(ctx, x, y, stamps):
    """Injected flux as seen in the F146 cutout HostData would build at (x, y)."""
    c0, _ = ctx.cell.cutout(ctx.cell.img["f146"], x, y, V.HALF)
    return (c0 + stamps["f146"]) - c0


def test_ensemble_injection_alignment():
    """Bug B1: ensemble() reused the same injection stamp at every jitter. When a 0.3 px jitter changes round(x),
    the stamp must move by one pixel so the injected sky flux stays on the same sky pixels."""
    ctx = SynthCtx(host=True)
    x = np.floor(ctx.cell.hx) + 0.35          # +0.3 px crosses the rounding boundary
    y = np.floor(ctx.cell.hy) + 0.0
    st = lens_stamps(ctx)
    crossed = 0
    for jx, jy in V.ENSEMBLE_JITTER:
        x2, y2 = x + jx, y + jy
        dx = int(round(x)) - int(round(x2))
        dy = int(round(y)) - int(round(y2))
        if dx == 0 and dy == 0:
            continue
        crossed += 1
        base = _inj_signal(ctx, x, y, st)
        want = V._shift_int(base, dx, dy)                         # same sky pixels in the jittered cutout
        got = _inj_signal(ctx, x2, y2, V.realign_stamps(st, x, y, x2, y2))
        bug = _inj_signal(ctx, x2, y2, st)                          # pre-fix behaviour
        inner = (slice(2, -2), slice(2, -2))
        assert np.allclose(got[inner], want[inner]), "realigned stamp is not on the same sky pixels"
        assert not np.allclose(bug[inner], want[inner]), "test does not exercise the bug"
    assert crossed >= 1


def test_sie_deflection():
    worst, (ax, ay) = V.LM.selftest()
    assert worst < 1e-3, worst
    assert abs(ax - 1.3) < 1e-3 and abs(ay) < 1e-6
    # SIS (q -> 1): images of a source at beta lie at theta_E + beta and -(theta_E - beta) on the axis
    te, beta = 1.2, 0.3
    for th in (te + beta, -(te - beta)):
        a, _ = V.LM.sie_alpha(np.array(th), np.array(0.0), te, 0.9999, 0.0)
        assert abs((th - a) - beta) < 2e-3


def test_recovered_injection():
    ctx = SynthCtx(host=True)
    r = V.process(ctx, ctx.cell.hx, ctx.cell.hy, inject=lens_stamps(ctx))
    d = V.decide(r, T=50)
    assert r["status"] == "ok" and not r["screened"]
    assert d["detected"], (r["score"], r["checks"])
    assert abs(r["theta_e"] - 1.5) / 1.5 < 0.10, r["theta_e"]
    return r


def test_empty_sky_null():
    ctx = SynthCtx(host=False, seed=3)
    r = V.process(ctx, 210.0, 205.0)
    assert r["status"] == "ok"
    assert not V.decide(r, T=50)["detected"], r.get("score")


def test_determinism():
    ctx = SynthCtx(host=True, seed=5)
    st = lens_stamps(ctx, theta_e=1.2, mag=22.0)
    a = V.process(ctx, ctx.cell.hx, ctx.cell.hy, inject=st)
    b = V.process(ctx, ctx.cell.hx, ctx.cell.hy, inject=st)
    for k in ("score", "theta_e", "chi2_lens", "chi2_alt"):
        assert a[k] == b[k], (k, a[k], b[k])
    assert a["checks"]["counter"] == b["checks"]["counter"]


if __name__ == "__main__":
    import time
    for f in (test_sie_deflection, test_ensemble_injection_alignment, test_recovered_injection, test_empty_sky_null,
              test_determinism):
        t = time.time()
        f()
        print("PASS", f.__name__, "%.1f s" % (time.time() - t))
