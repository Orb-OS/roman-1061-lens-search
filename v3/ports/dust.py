"""Dust-reddening check for arcs that come out REDDER than their host (port of the counterimage lane's dust test).

Source: <ARCHIVE>/02_projects/orb-ai-rnd/roman-telescope/record-20261209/research/
        roman-counterimage-20261208/examiner/dust_audit.py and REPORT.md (L012487 section).
Their finding: L012487's ridge was 0.188-0.209 mag redder than the host in F062-F158 and 0.091-0.102 mag redder in
F106-F213. One extra foreground dust screen (CCM89, R_V = 3.1, at the host photometric z = 0.64, intrinsic
f_nu ~ lambda^2 weighting, public Roman passbands) fitted to the median F062-F158 excess (A_V = 0.19) forecast
0.107 mag in F106-F213, inside the measured range. So "redder than the host" was fully explained by dust on a
host-coloured feature: redness alone is not evidence of a background (lensed) source.

What this module does: given an arc-minus-host colour excess in one band pair (positive = arc redder), fit the single
differential screen A_V that reproduces it, forecast the excess in a second, independent band pair, and say whether
the observed second-pair excess is consistent with that forecast.
    DUST_COMPATIBLE    the second pair agrees with the one-screen forecast -> redness explainable by dust on a
                       host-coloured feature; the colour test must not count the redness as lensing evidence
    DUST_INCONSISTENT  the second pair is outside the forecast tolerance -> a single screen does not explain it
    NOT_REDDER         the first-pair excess is <= 0 (arc not redder): the check does not apply
    NO_SECOND_PAIR     no independent second pair supplied: only A_V is reported (no test)

PASSBANDS: the lane integrated the SVO Roman filter profiles (XML, not present on this host; no network use here).
The default here is TOP-HAT passbands with the edges below. UNVERIFIED: top-hats approximate the real throughputs;
F062/F106/F158/F213 edges are as quoted in the lane's band-test RESULTS.md (NASA WFI page); F087, F129, F146, F184
edges are from general knowledge of the WFI filter set and are UNVERIFIED. Pass real curves via `bands=` when
available. Test test_ports.py::test_dust_reproduces_lane checks that the top-hat version lands near the lane's
SVO-based numbers (A_V 0.19, forecast 0.107).
numpy only.
"""
import numpy as np

TOPHAT_UM = {
    "f062": (0.48, 0.76), "f087": (0.76, 0.977), "f106": (0.927, 1.192), "f129": (1.131, 1.454),
    "f158": (1.380, 1.774), "f184": (1.683, 2.000), "f213": (1.95, 2.30), "f146": (0.927, 2.000),
}


def ccm89(x, rv=3.1):
    """Cardelli, Clayton & Mathis (1989) A_lambda / A_V at x = 1/lambda_rest [1/micron], 0.3 < x < 8 (as dust_audit.py,
    which stops at 5.9: UV bump region and FUV term not needed for Roman at z < ~1.5)."""
    x = np.asarray(x, float)
    if x.min() <= 0.3 or x.max() >= 5.9:
        raise ValueError("rest-frame wavelength outside the 0.17-3.3 micron range of this CCM89 implementation")
    y = x - 1.82
    a = np.polyval([.32999, -.77530, .01979, .72085, -.02427, -.50447, .17699, 1.], y)
    b = np.polyval([-2.09002, 5.30260, -.62251, -5.38434, 1.07233, 2.28305, 1.41338, 0], y)
    vis = a + b / rv
    ir = (.574 - .527 / rv) * x ** 1.61
    uv = 1.752 - .316 * x - .104 / ((x - 4.67) ** 2 + .341) + (-3.09 + 1.825 * x + 1.206 / ((x - 4.62) ** 2 + .263)) / rv
    return np.where(x < 1.1, ir, np.where(x < 3.3, vis, uv))


def _band(name_or_curve, n=4001):
    if isinstance(name_or_curve, str):
        lo, hi = TOPHAT_UM[name_or_curve]
        lam = np.exp(np.linspace(np.log(lo), np.log(hi), n))
        return lam, np.ones_like(lam)
    lam, thr = (np.asarray(v, float) for v in name_or_curve)
    ell = np.linspace(np.log(lam[0]), np.log(lam[-1]), n)
    w = np.exp(ell)
    return w, np.interp(w, lam, thr)


def screen_dmag(band, av, z, rv=3.1, spec_index=2.0):
    """Magnitude change of a band under a screen A_V at redshift z, source weight f_nu ~ lambda^spec_index
    (dust_audit.py: transmission x w^2 integrated in ln lambda)."""
    lam, thr = _band(band)
    ell = np.log(lam)
    wgt = thr * lam ** spec_index
    k = ccm89((1 + z) / lam, rv)
    num = np.trapezoid(wgt * 10 ** (-0.4 * av * k), ell) if hasattr(np, "trapezoid") else np.trapz(wgt * 10 ** (-0.4 * av * k), ell)
    den = np.trapezoid(wgt, ell) if hasattr(np, "trapezoid") else np.trapz(wgt, ell)
    return float(-2.5 * np.log10(num / den))


def screen_colour(pair, av, z, **kw):
    """Colour change (blue - red) in mag produced by a screen A_V; positive = redder."""
    return screen_dmag(pair[0], av, z, **kw) - screen_dmag(pair[1], av, z, **kw)


def fit_av(excess, pair, z, av_max=5.0, **kw):
    """Single differential screen reproducing a colour excess (mag, positive = redder) in `pair`. Bisection."""
    if excess <= 0:
        return None
    lo, hi = 0.0, av_max
    if screen_colour(pair, hi, z, **kw) < excess:
        return float("inf")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if screen_colour(pair, mid, z, **kw) < excess:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def dust_check(excess1, pair1, z, pair2=None, excess2=None, err2=None, interval2=None, tol=None, **kw):
    """excess = (arc colour - host colour) in mag, positive = arc redder.

    Consistency for the second pair: inside `interval2` (lo, hi) if given (their sector-envelope rule), else
    |excess2 - forecast| <= max(2 * err2, tol or 0.02)."""
    out = dict(pair1=list(pair1), excess1=float(excess1), z=float(z), passbands="top-hat (UNVERIFIED)" if all(
        isinstance(b, str) for b in list(pair1) + list(pair2 or [])) else "supplied curves")
    if excess1 <= 0:
        out.update(result="NOT_REDDER", av=None)
        return out
    av = fit_av(excess1, pair1, z, **kw)
    out["av"] = av
    if pair2 is None or excess2 is None or not np.isfinite(av):
        out["result"] = "NO_SECOND_PAIR" if np.isfinite(av) else "DUST_INCONSISTENT"
        return out
    fc = screen_colour(pair2, av, z, **kw)
    out.update(pair2=list(pair2), excess2=float(excess2), forecast2=fc)
    if interval2 is not None:
        ok = interval2[0] <= fc <= interval2[1]
        out["rule"] = "forecast inside the observed second-pair interval"
    else:
        t = max(2 * (err2 or 0.0), tol if tol is not None else 0.02)
        ok = abs(excess2 - fc) <= t
        out["rule"] = "|observed - forecast| <= max(2 err2, tol)"
        out["tolerance"] = t
    out["result"] = "DUST_COMPATIBLE" if ok else "DUST_INCONSISTENT"
    return out
