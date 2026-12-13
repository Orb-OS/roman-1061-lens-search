"""Detector v3 core: detector v2.1 (imported, never copied) plus a PSF-cross-convolved colour-difference channel.

v3 runs v2core.process unchanged. Two hooks capture v2's internal objects while it runs (the HostData and stage-1 host
fit, and the final lens fit passed to v2core.checks); nothing in v2 is altered and the v2 record is returned exactly
as v2 wrote it. From the captured objects v3 adds a colour-difference channel; v2's Delta BIC stays the achromatic
channel. The two are combined as features by the predeclared rule (PREDECLARATION_v3.md), not one replacing the other.

Colour-difference channel (instruction from the lead, 11 Dec: full 2D PSF cross-convolution before every colour
measurement, empirical per-band PSFs, never Gaussians):
  1. host-subtracted residual per band: data - (stage-1 host shape x per-band amplitude) - per-band background;
  2. for each colour pair (blue b, red r) in PAIRS = (F062, F158), (F106, F213): full 2D cross-convolution,
     b' = b (*) PSF_r and r' = r (*) PSF_b, so both carry PSF_b (*) PSF_r exactly (no deconvolution);
     the PSFs are the cell's empirical stacked-star PSFs (v2core.build_psf via v2core.CellContext);
  3. alpha_p = sum(host_b') / sum(host_r') inside R <= 1.5" (the host's own colour);
     D_p = res_b' - alpha_p res_r': host light and host-shaped model error cancel; light bluer than the host survives;
  4. features:
       cd_mf_sn   matched-filter S/N of v2's best-fit lensed-source image in D (template u (*) PSF_b (*) PSF_r per
                  pair; inverse-variance combination of the pairs). Fitted hosts only (None when v2 screened).
       cd_arc_dcol  arc colour minus host colour per pair (mag; negative = arc bluer than the host)
       cd_abs_sn  |cd_mf_sn|, and cd_side (bluer / redder / host-like at |S/N| 3): the channel is TWO-SIDED
                  (Ops, 11 Dec): an arc redder than the host is flagged as well as a bluer one (NIR finds red sources)
       cd_seg_sn  best aperture S/N of a tangential blue-excess segment at 0.3-3.2" (every host); detection map =
                  the pair-combined D filtered with the cross-convolved empirical PSF (a matched filter, no Gaussian);
                  cd_seg_red_sn the same for red excess (-D); cd_seg_abs_sn the larger of the two
       cd_nseg    tangential segments with aperture S/N >= 3
  Noise: exact linear propagation of the per-pixel err maps (err scale s and correlated-noise factor f as v2) through
  the cross-convolution kernels and the aperture or template, plus EPS_C x (matched host-blue light) in quadrature
  (host colour-gradient systematic).

Cross-convolution is v3/ports/crossconv.py (the counterimage lane's method, ported by another agent): kernels are
the positive-clipped unit-sum empirical PSFs and pixels with < 99.5% kernel coverage are dropped. The dust-reddening
check (v3/ports/dust.py) is applied to arcs that come out redder than their host and is recorded beside them
(PORT_NOTES R5: a redder arc's colour is reported with its dust verdict; it is still a feature in the ensemble).
numpy + scipy only.
"""
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "v2"))
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(HERE))
import v2core as V        # noqa: E402  (imported, never edited: v3's base fitter)

VERSION = "v3.0"
PAIRS = (("f062", "f158"), ("f106", "f213"))   # the lane's and the prior's colour pairs
EPS_C = 0.03               # host colour-gradient systematic, fraction of matched host-blue light (as v2's EPS)
ALPHA_R_AS = 1.5           # host colour (alpha) measured inside this radius
SEG_RMIN, SEG_RMAX = 0.3, 3.2
SEG_THRESH = 2.5
TANG_MAX_DEG = 30.0


def conv_same(img, ker):
    """'same'-size linear convolution by FFT (kernel centred, odd size)."""
    sh = tuple(sfft.next_fast_len(s + k - 1, real=True) for s, k in zip(img.shape, ker.shape))
    out = sfft.irfft2(sfft.rfft2(img, sh) * sfft.rfft2(ker, sh), sh)
    o0, o1 = ker.shape[0] // 2, ker.shape[1] // 2
    return out[o0:o0 + img.shape[0], o1:o1 + img.shape[1]]


try:                                               # the counterimage lane's cross-convolution (another agent's port)
    from ports import crossconv as XC
except ImportError:                                # pragma: no cover
    XC = None


def _unit(psf):
    return XC.positive_unit(psf) if XC else psf / psf.sum()


def _matched(pa, pb):
    if XC:
        return XC.matched_kernel(pa, pb)
    return conv_same(_embed(pa, pa.shape[0] + pb.shape[0] - 1), pb)


def psf_kinds(ctx):
    """PSF provenance per band; v3 records any non-empirical PSF (v2core falls back to a Gaussian with < 8 stars)."""
    return {b: ctx.psf_info.get(b, {}).get("kind") for b in ctx.psf_info}


# ============================================================================ hooks into v2core.process
_CAP = {}


@contextmanager
def capture():
    """Wrap v2core.stage_host and v2core.checks so the objects v2 builds are visible to v3. v2's results are
    unchanged (the wrappers call the originals and return their values)."""
    orig_sh, orig_ch = V.stage_host, V.checks

    def sh(hd):
        out = orig_sh(hd)
        _CAP["hd"], _CAP["hp"], _CAP["stage1"] = hd, out[0], out
        return out

    def ch(hd, fit, bands, *a, **k):
        _CAP["fit"], _CAP["bands"] = fit, bands
        return orig_ch(hd, fit, bands, *a, **k)

    _CAP.clear()
    V.stage_host, V.checks = sh, ch
    try:
        yield _CAP
    finally:
        V.stage_host, V.checks = orig_sh, orig_ch


# ============================================================================ colour-difference channel
class Pair:
    """One cross-convolved colour pair: D = res_b (*) P_r - alpha res_r (*) P_b."""

    def __init__(self, cc, b, r):
        hd = cc.hd
        P = hd.ctx.psf
        self.b, self.r = b, r
        self.Pb, self.Pr = _unit(P[b]), _unit(P[r])
        self.Pbr = _matched(P[b], P[r])                                  # PSF_b (*) PSF_r
        if XC:
            self.rb, self.rr, cov = XC.cross_convolve(cc.res[b], cc.res[r], P[b], P[r], cc.valid, cc.valid)
            self.hb, self.hr, _ = XC.cross_convolve(cc.host[b], cc.host[r], P[b], P[r])
            cc.valid = cc.valid & cov
        else:
            self.rb, self.rr = conv_same(cc.res[b], self.Pr), conv_same(cc.res[r], self.Pb)
            self.hb, self.hr = conv_same(cc.host[b], self.Pr), conv_same(cc.host[r], self.Pb)
        core = hd.R <= ALPHA_R_AS
        self.alpha = float(self.hb[core].sum() / max(self.hr[core].sum(), 1e-30))
        self.ok = bool(np.isfinite(self.alpha) and self.alpha > 0)
        self.D = self.rb - self.alpha * self.rr
        self.var0 = {b: cc.var0[b], r: cc.var0[r]}
        # terms: (band, kernel, coefficient) of D in the band residuals
        self.terms = ((b, self.Pr, 1.0), (r, self.Pb, -self.alpha))

    def project_var(self, w):
        """Variance of sum(w * D): exact propagation through the cross-convolution kernels + host systematic."""
        v = 0.0
        for band, k, c in self.terms:
            a = conv_same(w, k[::-1, ::-1])                # back-projection of the weight through the kernel
            v += c * c * float((a * a * self.var0[band]).sum())
        v += (EPS_C * float((np.abs(w) * np.abs(self.hb)).sum())) ** 2
        return v

    def term_sd(self, w, i):
        """Statistical sd of sum(w * band-term i) (i = 0 blue, 1 red), unscaled by the term coefficient."""
        band, k, _ = self.terms[i]
        a = conv_same(w, k[::-1, ::-1])
        return float(np.sqrt((a * a * self.var0[band]).sum()))

    def var_map(self, g):
        """Per-pixel variance of D (*) g."""
        out = 0.0
        for band, k, c in self.terms:
            gk = conv_same(_embed(k, k.shape[0] + g.shape[0] - 1), g)
            out = out + c * c * conv_same(self.var0[band], gk * gk)
        return out + (EPS_C * conv_same(np.abs(self.hb), g)) ** 2


class ColourChannel:
    def __init__(self, hd, hp):
        self.ok = False
        self.hd = hd
        need = sorted({b for p in PAIRS for b in p})
        if not all(b in hd.ctx.bands and b in hd.ctx.psf for b in need):
            self.why = "missing band or PSF"
            return
        m = V.Model(hd, "host", tuple(need), hd.fitmask())
        m.set_weights(None)
        _, amps = m.solve(hp, full=True)
        ims = m.images(hp, amps)
        self.valid = hd.allvalid
        self.res, self.host, self.var0 = {}, {}, {}
        for b in need:
            self.res[b] = np.where(self.valid, hd.D[b] - ims[b]["host"] - ims[b]["bg"], 0.0)
            self.host[b] = ims[b]["host"]
            e = np.where(np.isfinite(hd.E[b]) & self.valid, hd.E[b], 0.0)
            self.var0[b] = e ** 2 * hd.ctx.noise[b]["f"]
        self.pairs = [Pair(self, b, r) for b, r in PAIRS]
        if not all(p.ok for p in self.pairs):
            self.why = "host colour undefined"
            return
        self.ok = True

    def matched_filter(self, u):
        """Inverse-variance combination over pairs of the template amplitude in D; S/N and per-pair arc colour
        relative to the host (mag, negative = bluer)."""
        reg = self.valid & (self.hd.R <= V.RFIT_AS)
        num = den = 0.0
        dcol = {}
        for p in self.pairs:
            t = conv_same(u, p.Pbr) * reg
            tt = float((t * t).sum())
            if tt <= 0:
                continue
            a = float((t * p.D).sum()) / tt
            s2 = p.project_var(t) / tt ** 2
            num += a / s2
            den += 1.0 / s2
            fb, fr = float((t * p.rb).sum()) / tt, float((t * p.rr).sum()) / tt
            sb, sr = p.term_sd(t, 0) / tt, p.term_sd(t, 1) / tt
            ok = fb > 0 and fr > 0
            dcol["%s-%s" % (p.b, p.r)] = (float(-2.5 * np.log10((fb / fr) / p.alpha)) if ok else None)
            dcol["%s-%s_err" % (p.b, p.r)] = (float(1.0857 * np.hypot(sb / fb, sr / fr)) if ok else None)
        if den <= 0:
            return None, dcol
        return float(num / den * np.sqrt(den)), dcol

    def segments(self, sign=1):
        """Colour-excess segments of the pair-combined D at 0.3-3.2" (neighbours masked by v2's external mask):
        sign=+1 bluer than the host, sign=-1 redder (two-sided channel, Ops 11 Dec: NIR finds red sources too)."""
        hd = self.hd
        num = var = 0.0
        ws = []
        for p in self.pairs:
            g = p.Pbr                                      # matched filter: the cross-convolved empirical PSF
            vm = p.var_map(g)
            w = 1.0 / np.median(vm[hd.region & self.valid])
            ws.append(w)
            num = num + w * conv_same(p.D, g)
            var = var + w * w * vm
        snr = sign * num / np.sqrt(np.maximum(var, 1e-30))
        lab, n = ndimage.label((snr > SEG_THRESH) & hd.region & ~hd.ext & self.valid)
        out = []
        for k, sl in enumerate(ndimage.find_objects(lab), start=1):
            seg = lab[sl] == k
            if seg.sum() < 6:
                continue
            ys, xs = np.nonzero(seg)
            ys, xs = ys + sl[0].start, xs + sl[1].start
            w = np.clip(snr[ys, xs], 0, None)
            X, Y = hd.X[ys, xs], hd.Y[ys, xs]
            Rm = float((w * np.hypot(X, Y)).sum() / w.sum())
            if not (SEG_RMIN <= Rm <= SEG_RMAX):
                continue
            mx, my = (w * X).sum() / w.sum(), (w * Y).sum() / w.sum()
            cxx = (w * (X - mx) ** 2).sum() / w.sum()
            cyy = (w * (Y - my) ** 2).sum() / w.sum()
            cxy = (w * (X - mx) * (Y - my)).sum() / w.sum()
            ev = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
            lw = float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))
            ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
            tang = np.arctan2(my, mx) + np.pi / 2
            mis = float(np.degrees(abs(np.angle(np.exp(2j * (ang - tang)))) / 2))
            d = np.angle(np.exp(1j * (np.arctan2(Y, X) - np.arctan2(my, mx))))
            az = float(np.degrees(np.ptp(d)))
            ap = np.zeros(hd.shape, bool)
            ap[ys, xs] = True
            ap = ndimage.binary_dilation(ap, iterations=1).astype(float)
            # aperture S/N: inverse-variance combination of the pairs' aperture sums
            nn = dd = 0.0
            for p in self.pairs:
                s2 = p.project_var(ap)
                nn += float((ap * p.D).sum()) / s2
                dd += 1.0 / s2
            sn = float(sign * nn / np.sqrt(dd))
            out.append({"R": Rm, "sn": sn, "npix": int(len(ys)), "misalign_deg": mis, "lw": lw, "az_deg": az,
                        "tangential": bool((mis <= TANG_MAX_DEG and lw >= 1.3) or az >= 90.0)})
        return sorted(out, key=lambda s: -s["sn"])


def _embed(k, m):
    out = np.zeros((m, m))
    o = (m - k.shape[0]) // 2
    out[o:o + k.shape[0], o:o + k.shape[1]] = k
    return out


def colour_features(cap):
    """v3 colour-channel features from the captured v2 objects."""
    hd, hp = cap.get("hd"), cap.get("hp")
    if hd is None or hp is None:
        return {"ok": False, "why": "no host fit"}
    cc = ColourChannel(hd, hp)
    if not cc.ok:
        return {"ok": False, "why": cc.why}
    segs = cc.segments()
    tseg = [s for s in segs if s["tangential"]]
    rsegs = cc.segments(sign=-1)
    rtseg = [s for s in rsegs if s["tangential"]]
    out = {"ok": True, "alpha": {"%s-%s" % (p.b, p.r): p.alpha for p in cc.pairs}, "psf_kind": psf_kinds(hd.ctx),
           "cd_seg_sn": float(tseg[0]["sn"]) if tseg else 0.0,
           "cd_seg_any_sn": float(segs[0]["sn"]) if segs else 0.0,
           "cd_nseg": int(sum(s["sn"] >= 3 for s in tseg)),
           "cd_seg_red_sn": float(rtseg[0]["sn"]) if rtseg else 0.0,
           "cd_seg_abs_sn": float(max(tseg[0]["sn"] if tseg else 0.0, rtseg[0]["sn"] if rtseg else 0.0)),
           "segments": segs[:5], "segments_red": rsegs[:5], "cd_mf_sn": None, "cd_abs_sn": None, "cd_side": None,
           "cd_arc_dcol": None}
    fit = cap.get("fit")
    if fit is not None:
        m = fit["lens"]["model"]
        _, cps = m.split(fit["lens"]["x"])
        sp = cps[0]
        u = m.lensed(sp[:10], sp[10], sp[11])
        out["cd_mf_sn"], out["cd_arc_dcol"] = cc.matched_filter(u)
        sn = out["cd_mf_sn"]
        if sn is not None:
            out["cd_abs_sn"] = float(abs(sn))     # two-sided: an arc of any colour different from the host
            out["cd_side"] = "bluer" if sn >= 3 else ("redder" if sn <= -3 else "host-like")
        out["dust"] = dust_feature(out["cd_arc_dcol"])
    return out


DUST_Z = 0.5      # deflector redshift assumed by the dust check: no host photo-z exists here (UNVERIFIED assumption)


def dust_feature(dcol):
    """Port of the lane's dust test (v3/ports/dust.py) on the arc-minus-host colours (positive = arc redder)."""
    try:
        from ports import dust as DU
    except ImportError:
        return {"result": "PORT_MISSING"}
    e1, e2 = (dcol or {}).get("f062-f158"), (dcol or {}).get("f106-f213")
    if e1 is None:
        return {"result": "NOT_MEASURED"}
    try:
        r = DU.dust_check(e1, ("f062", "f158"), DUST_Z, ("f106", "f213") if e2 is not None else None, e2,
                          err2=(dcol or {}).get("f106-f213_err"))
    except Exception as ex:      # recorded
        return {"result": "ERROR", "why": "%s: %s" % (type(ex).__name__, ex)}
    r["z_assumed"] = DUST_Z
    return r


# ============================================================================ rival-model gate and parity (ports)
def _gated(rec):
    """v2.2's cascade gate: v2core.stage1_detected at v2core.T_GATE (D7-F1: Delta BIC > 0, multiply imaged, tangential
    not FAIL); without that API, Delta BIC >= 0 and multiply imaged."""
    if hasattr(V, "stage1_detected"):
        return bool(V.stage1_detected(rec, getattr(V, "T_GATE", 0.0)))
    return bool(rec.get("score") is not None and rec["score"] >= 0 and (rec.get("checks") or {}).get("multiply_imaged"))


PARITY_BAND = "f158"       # the lane's better-powered parity band
N_BLOCKS = 40


def rival_feature(cap, rec):
    """Ring rival (v3/ports/rival.py): fitted only where it can matter (v2 lens fitted, Delta BIC >= 0, multiply
    imaged). gate: LENS_PREFERRED needs the lens to beat both the compact blend (v2 alt) and the ring."""
    if cap.get("fit") is None or rec.get("score") is None:
        return {"result": "NOT_RUN", "why": "v2 screened"}
    if not _gated(rec):
        return {"result": "NOT_RUN", "why": "not a stage-1 detection (v2.2 cascade gate)"}
    from ports import rival as RV
    hd, hp, st1 = cap["hd"], cap["hp"], cap["stage1"]
    _, him, hres, snr = st1
    segs = V.segments(hd, hres, snr, him["host"])
    rg = RV.fit_ring(hd, hp, him, segs, cap["bands"], cap["fit"]["hmods"])
    g = RV.gate(rec, rg["chi2"])
    g["ring_params"] = rg["params"]
    g["chi2_ring"] = rg["chi2"]
    return g


def parity_feature(cap, rec, rng_seed=20261218):
    """Image-parity test (v3/ports/parity.py) in F158 on the v2 lens model's two brightest images: the source is
    reconstructed from the primary image's residual pixels, forecast into the counter-image, and scored against its
    mirror; power from injections into real sky blocks of the same cell (off-source: blocks whose smoothed peak
    exceeds 5 sigma are skipped). Annotation only (see PREDECLARATION_v3.md)."""
    fit = cap.get("fit")
    if fit is None or rec.get("score") is None or not _gated(rec):
        return {"result": "NOT_RUN", "why": "not a stage-1 detection (v2.2 cascade gate)"}
    from ports import parity as PA
    hd = cap["hd"]
    b = PARITY_BAND
    m = fit["lens"]["model"]
    if b not in m.bands:
        return {"result": "NOT_RUN", "why": "no %s" % b}
    hp, cps = m.split(fit["lens"]["x"])
    sp = cps[0]
    u = m.lensed(sp[:10], sp[10], sp[11])
    comps = V.image_components(u)
    if len(comps) < 2:
        return {"result": "NOT_RUN", "why": "fewer than 2 model images"}
    ims = m.images(fit["lens"]["x"], fit["lens"]["amps"], bands=(b,))[b]
    res = hd.D[b] - ims["host"] - ims["bg"] - ims["nuis"]
    arc_mask = ndimage.binary_dilation(comps[0][1], iterations=2) & hd.allvalid
    cmask = ndimage.binary_dilation(comps[1][1], iterations=3) & hd.allvalid & ~arc_mask
    te, qm, phim, g1, g2 = sp[:5]
    lx, ly = sp[10], sp[11]

    def alpha(X, Y):
        ax, ay = V.LM.sie_alpha(X, Y, te, qm, phim)
        return ax + g1 * X + g2 * Y, ay + g2 * X - g1 * Y

    Xl, Yl = hd.X - lx, hd.Y - ly
    direct_int, _ = PA.forecast_from_arc(res, arc_mask, Xl, Yl, alpha, cmask)
    if direct_int.sum() <= 0:
        return {"result": "NOT_RUN", "why": "empty forecast"}
    sig = np.where(np.isfinite(hd.E[b]), hd.E[b], 1e30) * np.sqrt(hd.ctx.noise[b]["f"])
    # real sky blocks of the same shape from the cell's F158 image
    arr = hd.ctx.cell.img[b]
    ny, nx = arr.shape
    H = hd.shape[0]
    rng = np.random.default_rng(rng_seed)
    blocks, tries = [], 0
    sd = float(np.median(sig[hd.region]))
    while len(blocks) < N_BLOCKS and tries < 40 * N_BLOCKS:
        tries += 1
        y0, x0 = int(rng.integers(0, ny - H)), int(rng.integers(0, nx - H))
        blk = arr[y0:y0 + H, x0:x0 + H].astype(np.float64)
        if not np.isfinite(blk).all():
            continue
        blk = blk - np.median(blk)
        if ndimage.gaussian_filter(blk, 1.5)[cmask].max() > 5 * sd / 2.0:
            continue
        blocks.append(blk)
    if len(blocks) < 20:
        return {"result": "NOT_RUN", "why": "only %d sky blocks" % len(blocks)}
    try:
        r = PA.parity_test(res, sig, direct_int, cmask, blocks, psf=hd.ctx.psf[b])
    except Exception as ex:   # recorded
        return {"result": "ERROR", "why": "%s: %s" % (type(ex).__name__, ex)}
    r["n_blocks"] = len(blocks)
    return r


def process(ctx, x, y, inject=None, bands=None, do_checks=True):
    """v3 scoring of one host: the v2.1 record (unchanged) plus rec['v3'] colour features and timings."""
    t0 = time.time()
    with capture() as cap:
        rec = V.process(ctx, x, y, inject=inject, bands=bands, do_checks=do_checks)
        t1 = time.time()
        if rec.get("status") == "ok":
            try:
                rec["v3"] = colour_features(cap)
            except Exception as ex:          # recorded, never silently dropped
                rec["v3"] = {"ok": False, "why": "error: %s: %s" % (type(ex).__name__, ex)}
            t2 = time.time()
            for name, fn in (("rival", rival_feature), ("parity", parity_feature)):
                try:
                    rec["v3"][name] = fn(cap, rec)
                except Exception as ex:      # recorded
                    rec["v3"][name] = {"result": "ERROR", "why": "%s: %s" % (type(ex).__name__, ex)}
            rec["v3"]["seconds_ports"] = time.time() - t2
        else:
            rec["v3"] = {"ok": False, "why": rec.get("status")}
    rec["v3"]["version"] = VERSION
    rec["v3"]["seconds_v2"] = t1 - t0
    rec["v3"]["seconds_colour"] = time.time() - t1 - rec["v3"].get("seconds_ports", 0.0)
    return rec


# ============================================================================ v2.2 cascade with v3 features
def _shift_stamps(stamps, x0, y0, x1, y1):
    """Injection stamps are aligned to the cutout at round(x0), round(y0); re-align them to round(x1), round(y1)."""
    di, dj = int(round(x1)) - int(round(x0)), int(round(y1)) - int(round(y0))
    if di == 0 and dj == 0:
        return stamps
    return {b: np.roll(a, (-dj, -di), axis=(0, 1)) for b, a in stamps.items()}


def cascade(ctx, x, y, inject=None, **kw):
    """v2.2 cascade (v2core.stage1_detected at v2core.T_GATE, v2core.ensemble; imported) with v3's stage-1 features.
    Stage 1 is v3.process (v2 record + colour, rival, parity); gated hosts get v2's 5-jitter ensemble. Injection
    stamps are re-aligned to each jittered cutout by v2core itself (bug fix B1, v2core.realign_stamps); with an older
    v2core that lacks it, v3 re-aligns them here."""
    base = process(ctx, x, y, inject=inject, **kw)
    if not hasattr(V, "ensemble"):
        return {"version": VERSION, "base": V.VERSION, "stage1": base, "gated": None, "ensemble": None}
    gated = _gated(base)
    ens = None
    if gated:
        orig = V.process
        if not hasattr(V, "realign_stamps"):
            def proc(ctx_, x1, y1, inject=None, **k):
                if inject is not None:
                    inject = _shift_stamps(inject, x, y, x1, y1)
                return orig(ctx_, x1, y1, inject=inject, **k)
            V.process = proc
        try:
            t = time.time()
            ens = V.ensemble(ctx, x, y, base=base, inject=inject, **kw)
            ens["seconds"] = time.time() - t
        finally:
            V.process = orig
    return {"version": VERSION, "base": V.VERSION, "stage1": base, "gated": bool(gated), "ensemble": ens}


def decide_cascade(c, T, K, Tc=None, gate=False, feature="cd_mf_sn", llr_c=None):
    """v3 decision on a cascade record: v2.2 rule Rg at (T, Tc) from the ensemble, AND the stage-1 colour feature
    >= K (None = no condition), AND (gate) the stage-1 rival gate LENS_PREFERRED."""
    d = V.decide_cascade(c, T=T, Tc=Tc if Tc is not None else V.T_CONF, llr_c=llr_c if llr_c is not None else V.LLR_C)
    s1 = c.get("stage1") or {}
    okc = True
    if K is not None:
        v = cd_value(s1, feature)
        okc = v is not None and v >= K
    if gate:
        okc = okc and ((s1.get("v3") or {}).get("rival") or {}).get("result") == "LENS_PREFERRED"
    return {"detected": bool(d["detected"] and okc), "confirmed": bool(d["confirmed"] and okc)}


def theta_e(c):
    """theta_E of a cascade record: the ensemble median when gated, else the stage-1 fit."""
    e = c.get("ensemble")
    if e and e.get("theta_e") is not None:
        return e["theta_e"]
    return (c.get("stage1") or {}).get("theta_e")


# ============================================================================ decision
def cd_value(rec, feature):
    v3 = rec.get("v3") or {}
    if not v3.get("ok"):
        return None
    return v3.get(feature)


def decide(rec, T, K, feature="cd_mf_sn", rule=None, Tc=None, gate=False):
    """v3 decision: v2 detected at T (Delta BIC, multiply imaged, tangential not FAIL) AND colour feature >= K
    (K None = no colour condition) AND, if gate, the rival gate LENS_PREFERRED. Confirmed: v3 detected AND v2's
    confirmation rule at Tc (default T)."""
    d = V.decide(rec, T)
    c = V.decide(rec, T if Tc is None else max(T, Tc), rule)
    if K is None:
        okc = True
    else:
        v = cd_value(rec, feature)
        okc = v is not None and v >= K
    if gate:
        okc = okc and ((rec.get("v3") or {}).get("rival") or {}).get("result") == "LENS_PREFERRED"
    det = bool(d["detected"] and okc)
    return {"detected": det, "confirmed": bool(det and c["confirmed"])}
