"""Rival-model gate: the lens must beat a compact blend AND a ring (port of the band-test lane's model comparison).

Source: <ARCHIVE>/02_projects/orb-ai-rnd/roman-telescope/record-20261209/research/
        roman-band-test/PROTOCOL.md, RESULTS.md, models.py.
Their method: at a flagged candidate, fit a shared smooth host + sky plus (1) a blurred lens with one permitted
suppressed counterimage, (2) one or two compact sources, (3) a full or lopsided ring; accept the lens only when its
squared-error reduction beats BOTH rivals (a tie rejects). Their evidence (240 simulated lenses, 1,200 controls,
Gaussian sigma 1.15 px): 3/6 baseline false calls removed (2 compact impostors, 1 ring), 2/71 correct lenses lost
(called rings); at the broader 1.55 px blur 7 lost, one-sided 95% upper loss bound 5.41 points > their 5-point
ceiling. Their verdict: use the comparison to ANNOTATE candidates; evidence insufficient for automatic rejection.
Their limits: Gaussian PSF, template grid, unequal template counts.

What this port does, reusing v2core (imported, never edited):
  * compact blend = v2's own "alt" model (host + two free unlensed elliptical exponentials), already fitted by
    v2core.fit_pair with the empirical per-band PSFs; v2's score is Delta BIC(alt - lens);
  * ring = NEW: host + a full/lopsided elliptical ring centred on the host centre + one nuisance blob (the same
    nuisance freedom as v2's lens model, which carries one nuisance blob). Fitted with v2core.Model machinery
    (same pixels, weights, empirical PSF convolution, per-band nonnegative amplitudes, host shape fixed, host centre
    free) by a subclass registered as kind "ring";
  * gate: dBIC_blend = v2 score; dBIC_ring = (chi2_ring - chi2_lens)/nu - dk ln(n_eff) with v2's model-error
    correction nu (the alt model's reduced chi2, as v2core.process) and dk = 17 - 11 = 6 parameters.
    LENS_PREFERRED only if both > margin (default 0: a tie rejects, as theirs); otherwise RING_PREFERRED or
    BLEND_PREFERRED (whichever rival is better). Recommended use, per their evidence: an ANNOTATION, not an automatic
    reject, until a fresh-population loss bound is measured for this implementation (UNVERIFIED for v2/v3).

Ring parameters (6): r0 [arcsec], log width, q, phi, lopsided modulation m in [0, 0.95], modulation angle.
Template: exp(-0.5 ((r_ell - r0)/w)^2) * (1 + m cos(theta - theta_m)), unit sum, then the band's empirical PSF.
"""
import sys
from pathlib import Path

import numpy as np

_EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_EXP / "v2"))
sys.path.insert(0, str(_EXP))
import v2core as V   # noqa: E402  (imported, never edited)

RING_NAMES = ["r0", "lw", "q", "phi", "mod", "phim"]
RING_LO = [0.15, np.log(0.03), 0.3, -np.pi, 0.0, -2 * np.pi]
RING_HI = [V.RFIT_AS, np.log(1.0), 1.0, 2 * np.pi, 0.95, 2 * np.pi]
# Additive registration of a new model kind in v2core's lookup tables (no existing key is changed; v2's "host",
# "lens" and "alt" behave exactly as before).
V.COMPS.setdefault("ring", ["ring", "blob"])
V.NPAR.setdefault("ring", 6)
DK_RING = (V.NPAR["lens"] + V.NPAR["blob"]) - (V.NPAR["ring"] + V.NPAR["blob"])   # 6


def ring_template(X, Y, dx, dy, rp):
    r0, lw, q, phi, m, phm = rp
    rr = V._ell_r(X, Y, dx, dy, q, phi)
    th = np.arctan2(Y - dy, X - dx)
    img = np.exp(-0.5 * ((rr - r0) / np.exp(lw)) ** 2) * (1.0 + m * np.cos(th - phm))
    s = img.sum()
    return img / s if s > 0 else img


class RingModel(V.Model):
    """v2core.Model with kind 'ring': host + ring (centred on the host centre) + one nuisance blob."""

    def __init__(self, hd, bands, mask, host_fixed=None, os=1):
        super().__init__(hd, "ring", bands, mask, host_fixed=host_fixed, os=os)

    def comp_templates(self, j, cp, dx=None, dy=None):
        if V.COMPS["ring"][j] != "ring":
            return super().comp_templates(j, cp, dx, dy)
        key = tuple(np.round(cp, 12)) + (round(float(dx), 12), round(float(dy), 12))
        if self._cc[j][0] == key:
            return self._cc[j][1]
        X, Y = self._grid()
        u = ring_template(X, Y, dx, dy, cp)
        if self.os > 1:
            ny, nx = self.hd.shape
            u = u.reshape(ny, self.os, nx, self.os).mean(axis=(1, 3))
        res = (u, {b: self.hd.conv(u, b) for b in self.bands})
        self._cc[j] = (key, res)
        return res

    def fit(self, p0, max_nfev):
        lo = list(RING_LO) + list(V.BLOB_LO)
        hi = list(RING_HI) + list(V.BLOB_HI)
        if self.host_fixed is None:
            lo, hi = list(V.HOST_LO) + lo, list(V.HOST_HI) + hi
        else:
            lo, hi = lo + [-V.CEN_TOL, -V.CEN_TOL], hi + [V.CEN_TOL, V.CEN_TOL]
        lo, hi = np.array(lo), np.array(hi)
        p0 = np.clip(np.asarray(p0, float), lo + 1e-9, hi - 1e-9)
        return V.least_squares(self.resid, p0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=max_nfev,
                               diff_step=1e-3)


def ring_starts(hd, hp, segs):
    """Starts from the top segments: radius = segment flux-weighted radius, modulation toward the segment."""
    s1 = segs[0]
    s2 = segs[1] if len(segs) > 1 else dict(s1, x=-s1["x"], y=-s1["y"])
    hc = [hp[0], hp[1]]
    th = np.arctan2(s1["y"] - hp[1], s1["x"] - hp[0])
    w0 = np.log(np.clip(0.5 * s1["size"], 0.04, 0.6))
    out = []
    for q in (1.0, 0.75):
        for m in (0.0, 0.8):
            out.append([s1["R"], w0, q, hp[5], m, th] + V.blob_start(s2) + hc)
    return out


def fit_ring(hd, hp, him, segs, bands, hmods, stage2_nfev=25, polish_nfev=15):
    """Stage 2 on the stack (host shape fixed), then all bands jointly: the same staging as v2core.fit_pair."""
    base_mask = hd.fitmask()
    best = None
    for st in ring_starts(hd, hp, segs):
        m = RingModel(hd, ("stack",), base_mask, host_fixed=hp)
        m.set_weights({"stack": him["host"]})          # as v2core.fit_pair (stage-1 stack host model)
        r = m.fit(st, max_nfev=stage2_nfev)
        c = V.chi2(r.fun)
        if best is None or c < best[0]:
            best = (c, r.x)
    m = RingModel(hd, bands, base_mask, host_fixed=hp, os=V.OS_LENS)
    m.set_weights(hmods)
    r = m.fit(best[1], max_nfev=polish_nfev)
    rfull, amps = m.solve(r.x, full=True)
    return dict(chi2=V.chi2(rfull), x=r.x, params=dict(zip(RING_NAMES + ["nuis_" + k for k in V.BLOB_NAMES],
                                                           map(float, r.x[:11]))),
                n_eff=V.n_eff(m), amps={b: a.tolist() for b, a in amps.items()}, model=m)


def gate(rec_v2, chi2_ring, margin=0.0):
    """Decision from a v2 process() record (score, chi2_lens, chi2_alt, n_eff, chi2nu_alt) and the ring chi2."""
    ne, nu = rec_v2["n_eff"], rec_v2["chi2nu_alt"]
    d_blend = float(rec_v2["score"])
    d_ring = float((chi2_ring - rec_v2["chi2_lens"]) / nu - DK_RING * np.log(ne))
    if d_blend > margin and d_ring > margin:
        res = "LENS_PREFERRED"
    else:
        res = "RING_PREFERRED" if d_ring < d_blend else "BLEND_PREFERRED"
    return dict(result=res, dBIC_blend_minus_lens=d_blend, dBIC_ring_minus_lens=d_ring, margin=margin,
                use="annotation (their evidence does not support automatic rejection)")


def gate_scores(d_blend, d_ring, margin=0.0):
    """Pure decision rule on precomputed Delta BICs (rival minus lens)."""
    if d_blend > margin and d_ring > margin:
        return "LENS_PREFERRED"
    return "RING_PREFERRED" if d_ring < d_blend else "BLEND_PREFERRED"


def run_gate(ctx, x, y, bands=None, polish_nfev=12, margin=0.0, inject=None):
    """Full v2 scoring of one host plus the ring rival. Returns (v2 record, gate dict).
    inject: optional per-band stamps added to the cutout, exactly as v2core.process(inject=...)."""
    bands = tuple(bands or ctx.bands)
    hd = V.HostData(ctx, x, y, inject)
    if not hd.ok:
        return {"status": hd.status}, None
    hp, him, hres, snr = V.stage_host(hd)
    segs = V.segments(hd, hres, snr, him["host"])
    if not segs or segs[0]["sn"] < V.SCREEN_SN:
        return {"status": "ok", "screened": True}, None
    fit, hmods = V.fit_pair(hd, hp, him, segs, bands, polish_nfev=polish_nfev)
    L, A = fit["lens"], fit["alt"]
    ne = L["n_eff"]
    dk = sum(V.NPAR[c] for c in V.COMPS["lens"]) - sum(V.NPAR[c] for c in V.COMPS["alt"])
    nu = max(1.0, A["chi2"] / max(ne - sum(V.NPAR[c] for c in V.COMPS["alt"]) - 2 - 4 * len(bands), 1.0))
    rec = dict(status="ok", screened=False, score=float((A["chi2"] - L["chi2"]) / nu - dk * np.log(ne)),
               chi2_lens=L["chi2"], chi2_alt=A["chi2"], n_eff=ne, chi2nu_alt=nu,
               theta_e=float(L["xfull"][9]))
    rg = fit_ring(hd, hp, him, segs, bands, hmods, polish_nfev=polish_nfev)
    g = gate(rec, rg["chi2"], margin)
    g["ring_params"] = rg["params"]
    g["chi2_ring"] = rg["chi2"]
    return rec, g
