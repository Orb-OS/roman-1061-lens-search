"""B2 summary statistic and simulation-based estimator (frozen by FREEZE.json before held-out scoring).

Summary: counts c[m, k] of hosts in host-brightness bin m and statistic bin k, where k is (A = 0) or one of the
(A, R) bins of the host's strongest tangential arc-like residual segment. All hosts of the field are counted; there
is no per-host detection threshold or candidate list.

Model (per bin): c[m,k] ~ NegBin with mean  lam = (M_m - N_m) q0[m,k] + N_m q1[m,k](mu),  N_m = N M_m / M,
variance  lam + (M_m - N_m)^2 Var(q0) + N_m^2 Var(q1) + (S_SYS (M_m - N_m) q0)^2  (moment-matched).
The field's null-tail level is a free nuisance: q0 in every A > 0 bin is scaled by alpha (A = 0 takes the rest),
alpha profiled over ALPHA_GRID (1/3..3, flat in log), so the field calibrates its own null level from the shape
difference between null tails (mostly large R, any A) and lensed hosts.
q0: training-cell null hosts (Jeffreys-smoothed counts); q1(mu): training injection bank, importance-reweighted from
the log-uniform theta_E proposal to lognormal(mu, 0.4) truncated 0.5-2.5", per brightness bin.
Estimates: profile likelihood on an (N, mu) grid. N-hat = argmax; 68% / 95% intervals where 2 dlnL <= 1 / 3.84
(profiled over mu, N >= 0); sigma = half-width of the 68% interval. mu likewise, profiled over N; the reported mean
theta_E is b2core.te_mean(mu) (monotone in mu).
"""
import json

import numpy as np
from scipy.special import gammaln

import b2core as B

MAG_EDGES = (15.0, 20.5, 22.0001)                 # host F146 kron AB bins
A_EDGES = (0.0, 120.0, 400.0, np.inf)             # A > 0 bins (A = 0 is its own bin); set from training only
R_EDGES = (0.0, 0.9, 1.5, 3.01)                   # arc radius bins, arcsec
NK = 1 + (len(A_EDGES) - 1) * (len(R_EDGES) - 1)
NM = len(MAG_EDGES) - 1
MU_GRID = np.round(np.arange(0.5, 2.0001, 0.05), 4)
S_SYS_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
ALPHA_GRID = np.exp(np.linspace(np.log(1 / 3), np.log(3), 31))   # field null-tail scale (nuisance), flat in log


CCO_MAX_FRAC = 1.0    # segment kept if its fitted curvature centre lies within 1 x arc radius of the host centre
                      # (chosen on training cells only by explore_features.py; lens-centred curvature)
_SK = {k: i for i, k in enumerate(B.SEG_KEYS)}


def host_feature(segs):
    """(A, R) of a host: integrated S/N and radius of its strongest geometry-passing segment whose curvature is
    centred on the host (curv_centre_off <= CCO_MAX_FRAC x radius); (0, 0) if none."""
    best = (0.0, 0.0)
    for s in segs or []:
        if s[_SK["curv_centre_off"]] <= CCO_MAX_FRAC * s[_SK["radius"]] and s[_SK["sn_int"]] > best[0]:
            best = (float(s[_SK["sn_int"]]), float(s[_SK["radius"]]))
    return best


def features(seg_lists):
    f = np.array([host_feature(s) for s in seg_lists], float).reshape(-1, 2)
    return f[:, 0], f[:, 1]


def mag_bin(mag):
    return np.clip(np.searchsorted(MAG_EDGES, mag, side="right") - 1, 0, NM - 1)


def stat_bin(A, R):
    A, R = np.asarray(A, float), np.asarray(R, float)
    ia = np.clip(np.searchsorted(A_EDGES, A, side="left") - 1, 0, len(A_EDGES) - 2)
    ir = np.clip(np.searchsorted(R_EDGES, R, side="right") - 1, 0, len(R_EDGES) - 2)
    k = 1 + ia * (len(R_EDGES) - 1) + ir
    return np.where(A > 0, k, 0)


def counts(mag, A, R):
    c = np.zeros((NM, NK))
    np.add.at(c, (mag_bin(mag), stat_bin(A, R)), 1)
    return c


def te_weights(te, mu):
    prop = 1.0 / (te * np.log(B.TE_RANGE[1] / B.TE_RANGE[0]))
    return B.te_lognormal_pdf(te, mu) / prop


def build_model(null_hosts, bank, s_sys=0.0):
    """null_hosts: (mag, A, R) arrays of training pool hosts; bank: (mag_host, A, R, te) arrays of injections."""
    mag, A, R = null_hosts
    n0 = counts(mag, A, R)
    T = n0.sum(1, keepdims=True)
    q0 = (n0 + 0.5) / (T + 0.5 * NK)
    vq0 = (n0 + 0.5) / (T + 0.5 * NK) ** 2
    bm, bA, bR, bte = bank
    mb, kb = mag_bin(bm), stat_bin(bA, bR)
    q1 = np.zeros((len(MU_GRID), NM, NK))
    vq1 = np.zeros_like(q1)
    for u, mu in enumerate(MU_GRID):
        w = te_weights(bte, mu)
        for m in range(NM):
            sel = mb == m
            ws = w[sel]
            h = np.bincount(kb[sel], ws, minlength=NK) + 1e-3 * ws.sum() / NK   # tiny floor (no empty bins)
            q = h / h.sum()
            ess = ws.sum() ** 2 / max((ws ** 2).sum(), 1e-30)
            q1[u, m] = q
            vq1[u, m] = q * (1 - q) / max(ess, 1.0)
    return {"q0": q0, "vq0": vq0, "q1": q1, "vq1": vq1, "s_sys": float(s_sys)}


def _nb_logpmf(c, lam, var):
    var = np.maximum(var, lam * (1 + 1e-9))
    size = lam ** 2 / (var - lam)
    p = size / (size + lam)
    return gammaln(c + size) - gammaln(size) - gammaln(c + 1) + size * np.log(p) + c * np.log1p(-p)


def null_q(q0, vq0, alpha):
    """Null bin probabilities with the field's null-tail level scaled by alpha (A > 0 bins x alpha, A = 0 bin takes
    the remainder). alpha is a free per-field nuisance, profiled out (flat in log alpha on ALPHA_GRID)."""
    q = q0.copy()
    q[:, 1:] *= alpha
    q[:, 0] = np.clip(1.0 - q[:, 1:].sum(1), 1e-6, None)
    v = vq0.copy()
    v[:, 1:] *= alpha ** 2
    return q, v


def loglike_grid(model, c, N_grid):
    """lnL[N, mu] for observed counts c[m,k], profiled over the null-tail scale alpha."""
    Mm = c.sum(1)                                   # hosts per brightness bin in this field
    M = Mm.sum()
    f = (N_grid[:, None] / M) * Mm[None, :]         # N_m [nN, NM]
    q1, vq1, s = model["q1"], model["vq1"], model["s_sys"]
    out = np.full((len(N_grid), len(MU_GRID)), -np.inf)
    for a in ALPHA_GRID:
        q0, vq0 = null_q(model["q0"], model["vq0"], a)
        nul = (Mm[None, :] - f)[:, :, None] * q0[None]
        nvar = (Mm[None, :] - f)[:, :, None] ** 2 * vq0[None] + (s * nul) ** 2
        for u in range(len(MU_GRID)):
            lam = nul + f[:, :, None] * q1[u][None]
            var = lam + nvar + f[:, :, None] ** 2 * vq1[u][None]
            out[:, u] = np.maximum(out[:, u], _nb_logpmf(c[None], lam, var).sum((1, 2)))
    return out


def _interval(x, prof, level):
    """Interval of x where 2 (max - prof) <= level, linearly interpolated, clipped to the grid."""
    d = 2 * (prof.max() - prof)
    inside = np.nonzero(d <= level)[0]
    lo_i, hi_i = inside[0], inside[-1]

    def cross(i_in, i_out):                         # level crossing between an inside and an outside grid point
        if d[i_out] == d[i_in]:
            return x[i_in]
        return x[i_in] + (level - d[i_in]) * (x[i_out] - x[i_in]) / (d[i_out] - d[i_in])
    lo = x[0] if lo_i == 0 else cross(lo_i, lo_i - 1)
    hi = x[-1] if hi_i == len(x) - 1 else cross(hi_i, hi_i + 1)
    return float(lo), float(hi)


def estimate(model, c, n_max_frac=0.15, n_points=300):
    M = c.sum()
    nmax = max(n_max_frac * M, 20)
    step = max(0.1, nmax / n_points)
    N_grid = np.arange(0, nmax + step, step)
    L = loglike_grid(model, c, N_grid)
    profN = L.max(1)
    profU = L.max(0)
    iN, iU = np.unravel_index(np.argmax(L), L.shape)
    lo68, hi68 = _interval(N_grid, profN, 1.0)
    lo95, hi95 = _interval(N_grid, profN, 3.841)
    ulo, uhi = _interval(MU_GRID, profU, 1.0)
    ts0 = float(2 * (profN.max() - profN[0]))       # likelihood-ratio statistic for N = 0
    return {"M": float(M), "N_hat": float(N_grid[iN]), "lo68": lo68, "hi68": hi68, "lo95": lo95, "hi95": hi95,
            "sigma": (hi68 - lo68) / 2, "ts0": ts0, "excl0_95": bool(ts0 > 3.841), "at_grid_edge": bool(iN == len(N_grid) - 1),
            "mu_hat": float(MU_GRID[iU]), "mu_lo68": ulo, "mu_hi68": uhi,
            "te_mean_hat": B.te_mean(MU_GRID[iU]), "te_mean_lo68": B.te_mean(ulo), "te_mean_hi68": B.te_mean(uhi)}


def model_to_json(model):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in model.items()}


def model_from_json(d):
    return {k: (np.array(v) if isinstance(v, list) else v) for k, v in d.items()}


def binning_record():
    return {"MAG_EDGES": list(MAG_EDGES), "A_EDGES": [float(a) for a in A_EDGES], "R_EDGES": list(R_EDGES),
            "MU_GRID": [float(MU_GRID[0]), float(MU_GRID[-1]), 0.05], "S_SYS_GRID": list(S_SYS_GRID),
            "ALPHA_GRID": [float(ALPHA_GRID[0]), float(ALPHA_GRID[-1]), len(ALPHA_GRID)], "N_GRID": "0..max(0.15M,20), 300 steps (>=0.1)"}


if __name__ == "__main__":
    print(json.dumps(binning_record()))
