"""Pixel-level arc signatures S1-S7 on host-subtracted residual stamps (see ../PIXEL_SIGNATURES.md).

Input: one stamp from stamps.py (res[6,n,n], err[6,n,n], valid, ext, xc, yc, fwhm per band, sm_ratio per band).
Band order: f062 f106 f146 f158 f213 stack. numpy + scipy only. Every function returns a dict of scalars; the
first key listed in PRIMARY is the signature's score (larger = more lens-like).

  S1 polar unwrap + Radon/Hough-style line search (arcs are lines of slowly varying radius), block-shuffle null
  S2 Hessian ridge orientation: tangential ridge-energy fraction and signed S/N, tangential coherence length
  S3 cross-band pixel coherence: self-normalised sum of band-pair products of per-pixel S/N
  S4 persistent homology (union-find): H1 ring bottleneck around the centre; elongated tangential H0 components
  S5 source-plane compactness / multi-segment collapse over an SIE grid
  S6 counter-image parity, surface-brightness and colour consistency
  S7 wavelet scattering transform (hand-rolled Morlet) on the polar unwrap
"""
import numpy as np
from scipy import ndimage

PIX = 0.0549835
BANDS = ("f062", "f106", "f146", "f158", "f213", "stack")
IST = 5
RMIN_AS, RMAX_AS = 0.25, 3.2
PRIMARY = {"S1": "s1_peak_z", "S2": "s2_tang_sn", "S3": "s3_xband_t", "S4": "s4_h0_tang", "S5": "s5_multi",
           "S6": "s6_score", "S7": "s7_tang_ratio"}


# ============================================================================ shared preparation
class Prep:
    """Band-passed S/N maps. Host-model residuals carry smooth large-scale structure (stage-1 medians of -2 to -9
    smoothed-S/N units on test hosts), so every band is filtered with a difference of Gaussians (PSF sigma minus
    DOG_K x PSF sigma, normalised convolution over valid pixels), divided by the per-pixel sigma (v2 noise model,
    incl. the EPS x host term), and rescaled to unit robust scatter over the lens annulus (empirical noise; carries
    the correlated-noise factor). Arcs (radial width ~ PSF) survive; smooth host-model error does not."""

    DOG_K = 4.0

    def __init__(self, st, meta):
        self.res, self.err = st["res"].astype(np.float64), st["err"].astype(np.float64)
        n = self.res.shape[-1]
        self.n = n
        self.valid = st["valid"].astype(bool) & ~st["ext"].astype(bool)
        self.xc, self.yc = meta["xc"], meta["yc"]
        yy, xx = np.mgrid[0:n, 0:n]
        self.dx, self.dy = (xx - self.xc) * PIX, (yy - self.yc) * PIX
        self.R = np.hypot(self.dx, self.dy)
        self.TH = np.arctan2(self.dy, self.dx)
        self.ann = self.valid & (self.R >= RMIN_AS) & (self.R <= RMAX_AS)
        self.snr = np.zeros_like(self.res)
        self.sig = {}
        self.noise_scale = {}
        for k, b in enumerate(BANDS):
            e = self.err[k]
            ok = self.valid & np.isfinite(e) & (e > 0)
            s = meta["fwhm"][b] / 2.355 / PIX
            self.sig[b] = s
            r = np.where(ok, self.res[k], 0.0)
            okf = ok.astype(float)
            g1 = ndimage.gaussian_filter(r, s) / np.maximum(ndimage.gaussian_filter(okf, s), 1e-3)
            g2 = ndimage.gaussian_filter(r, self.DOG_K * s) / np.maximum(ndimage.gaussian_filter(okf, self.DOG_K * s), 1e-3)
            zz = np.where(ok, (g1 - g2) / np.where(ok, e, np.inf), 0.0)
            v = zz[self.ann]
            sc = 1.4826 * np.median(np.abs(v - np.median(v))) if v.size > 50 else 1.0
            sc = max(sc, 1e-12)
            self.noise_scale[b] = float(sc)
            self.snr[k] = zz / sc
        self.S = np.where(self.ann, self.snr[IST], 0.0)          # annulus-masked stack S/N map
        self._polar = None

    def polar(self, nr=54, nth=256):
        if self._polar is None:
            r = np.linspace(RMIN_AS, RMAX_AS, nr) / PIX
            th = np.arange(nth) * 2 * np.pi / nth
            Rg, Tg = np.meshgrid(r, th, indexing="ij")
            X, Y = self.xc + Rg * np.cos(Tg), self.yc + Rg * np.sin(Tg)
            P = ndimage.map_coordinates(self.S, [Y, X], order=1, mode="constant")
            self._polar = (P, r * PIX, th)
        return self._polar


# ============================================================================ S1: polar unwrap + line search
def _best_window(row, Lmin):
    """max over circular windows of length >= Lmin of sum/sqrt(len). O(n * few) via prefix sums on 2n."""
    n = row.size
    x = np.concatenate([row, row])
    P = np.concatenate([[0.0], np.cumsum(x)])
    best = -np.inf
    for L in (Lmin, 2 * Lmin, 4 * Lmin, 8 * Lmin):
        if L > n:
            break
        v = (P[L:L + n] - P[:n]) / np.sqrt(L)
        best = max(best, float(v.max()))
    return best


def _line_stat(P, slopes, Lmin):
    """Max windowed line sum over radius rows and small slopes (dr/dtheta in rows per column): a Radon/Hough
    transform restricted to near-constant-radius lines, with windowing so partial arcs count."""
    nr, nth = P.shape
    cols = np.arange(nth)
    best, arg = -np.inf, None
    for s in slopes:
        off = s * (cols - nth / 2)
        for i in range(nr):
            rr = i + off
            ok = (rr >= 0) & (rr <= nr - 1)
            if ok.mean() < 0.5:
                continue
            r0 = np.clip(np.floor(rr).astype(int), 0, nr - 2)
            f = np.clip(rr - r0, 0, 1)
            row = np.where(ok, (1 - f) * P[r0, cols] + f * P[r0 + 1, cols], 0.0)
            v = _best_window(row, Lmin)
            if v > best:
                best, arg = v, (i, s)
    return best, arg


def s1(p, n_null=12, seed=1):
    P, r, th = p.polar()
    nth = P.shape[1]
    Lmin = 12                                    # 12 of 256 columns = 17 deg
    slopes = (0.0, 0.08, -0.08, 0.2, -0.2)       # rows per column: up to ~0.8" radius change over 90 deg
    peak, arg = _line_stat(P, slopes, Lmin)
    rng = np.random.default_rng(seed)
    blk = 8                                      # ~PSF-width angular blocks (8 cols = 11 deg)
    nb = nth // blk
    nulls = []
    for _ in range(n_null):
        perm = rng.permutation(nb)
        Q = P[:, (perm[:, None] * blk + np.arange(blk)[None, :]).ravel()]
        nulls.append(_line_stat(Q, (0.0,), Lmin)[0])
    mu, sd = float(np.mean(nulls)), float(np.std(nulls) + 1e-6)
    return {"s1_peak": peak, "s1_peak_z": (peak - mu) / sd, "s1_null_mu": mu,
            "s1_radius": float(r[arg[0]]) if arg else None}


# ============================================================================ S2: Hessian ridges
def s2(p):
    s = p.sig["stack"]
    S = p.S
    Hxx = ndimage.gaussian_filter(S, s, order=(0, 2))
    Hyy = ndimage.gaussian_filter(S, s, order=(2, 0))
    Hxy = ndimage.gaussian_filter(S, s, order=(1, 1))
    tr, det = Hxx + Hyy, Hxx * Hyy - Hxy ** 2
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    lmin = tr / 2 - disc                                   # most negative curvature (across a bright ridge)
    lmax = tr / 2 + disc
    # ridge direction = eigenvector of lmax (along the ridge); angle of that eigenvector
    ang = 0.5 * np.arctan2(2 * Hxy, Hxx - Hyy)             # eigenvector of lmax = along the ridge
    ridge = (lmin < 0) & (np.abs(lmin) > np.abs(lmax)) & (S > 1.5) & p.ann
    w = np.where(ridge, -lmin * s * s * np.clip(S, 0, None), 0.0)   # scale-normalised curvature x S/N
    tang = p.TH + np.pi / 2
    c2 = np.cos(2 * (ang - tang))                          # +1 tangential ridge, -1 radial
    W = w.sum()
    if W <= 0:
        return {"s2_tang_frac": 0.5, "s2_tang_sn": 0.0, "s2_coh_len": 0.0}
    frac = float((w * (1 + c2) / 2).sum() / W)
    tsn = float((w * c2).sum() / np.sqrt((w * w).sum()))
    # coherence length: largest connected set of strongly tangential ridge pixels, in arcsec of arc length
    tm = ridge & (c2 > 0.7)
    lab, nlab = ndimage.label(tm, structure=np.ones((3, 3)))
    L = 0.0
    for k in range(1, nlab + 1):
        m = lab == k
        if m.sum() < 4:
            continue
        th = p.TH[m]
        rm = p.R[m].mean()
        # angular span via largest gap
        t = np.sort(np.mod(th, 2 * np.pi))
        gaps = np.diff(np.concatenate([t, [t[0] + 2 * np.pi]]))
        span = 2 * np.pi - gaps.max()
        L = max(L, float(span * rm))
    return {"s2_tang_frac": frac, "s2_tang_sn": tsn, "s2_coh_len": L}


# ============================================================================ S3: cross-band coherence
def s3(p):
    m = p.ann
    Z = p.snr[:5][:, m]                      # smoothed per-band S/N at each annulus pixel
    if Z.shape[1] < 20:
        return {"s3_xband_t": 0.0, "s3_pos_frac": 0.0}
    tot = (Z.sum(0) ** 2 - (Z * Z).sum(0)) / 2          # sum over band pairs b<c of z_b z_c, per pixel
    t = float(tot.sum() / np.sqrt((tot * tot).sum() + 1e-12))
    # concentrated version: only pixels where the band-mean S/N is positive and the pair-sum is in the top 5%
    k = max(20, int(0.05 * tot.size))
    top = np.sort(tot)[-k:]
    bot = -np.sort(-(-tot))[:k]
    conc = float((top.sum() + bot.sum()) / np.sqrt((top ** 2).sum() + (bot ** 2).sum() + 1e-12))
    return {"s3_xband_t": t, "s3_conc": conc, "s3_pos_frac": float((Z > 1).all(0).mean())}


# ============================================================================ S4: persistent homology
class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        p = self.p
        r = a
        while p[r] != r:
            r = p[r]
        while p[a] != r:
            p[a], a = r, p[a]
        return r


def s4(p, min_pers=2.0):
    """Superlevel filtration of the stack S/N map on the lens annulus (4-connectivity, elder rule).
    H0: each finite pair (birth at a local max b, death at merge level d) with persistence b-d >= min_pers is scored
    by its persistence times its tangential elongation at the death level; s4_h0_tang = max of that.
    H1 (ring around the centre, Alexander duality): the loop around the host exists for levels below the bottleneck
    value of the max-min path from the centre to the outside, i.e. s4_ring = maximin over closed curves around the
    centre of the minimum S/N along the curve (computed as the level at which centre and outside connect in the
    sublevel filtration)."""
    n = p.n
    F = np.where(p.ann, p.S, 0.0)
    Ff = F.ravel()
    idx = np.flatnonzero(Ff > 0)                       # superlevel filtration down to level 0 (the noise mean)
    order = idx[np.argsort(-Ff[idx], kind="stable")]
    uf = UF(n * n)
    on = np.zeros(n * n, bool)
    birth = np.zeros(n * n)
    members = {}
    dxf, dyf = p.dx.ravel(), p.dy.ravel()
    best = [0.0, 0.0]

    def elong(pix):
        if len(pix) < 5:
            return 1.0
        x, y = dxf[pix], dyf[pix]
        mx, my = x.mean(), y.mean()
        cxx, cyy, cxy = ((x - mx) ** 2).mean(), ((y - my) ** 2).mean(), ((x - mx) * (y - my)).mean()
        rr = np.hypot(mx, my) + 1e-9
        ux, uy = -my / rr, mx / rr                     # tangential unit vector at the centroid
        vt = cxx * ux * ux + cyy * uy * uy + 2 * cxy * ux * uy
        vr = cxx * uy * uy + cyy * ux * ux - 2 * cxy * ux * uy
        return float(np.sqrt(max(vt, 1e-6) / max(vr, (0.5 * PIX) ** 2)))

    def score(root, level):
        """Persistence x tangential elongation of the component's upper half (pixels >= max(death, birth/2)), so
        a long-lived peak is not credited with the shape of the low-level noise it merged with."""
        b_ = birth[root]
        pers = b_ - max(level, 0.0)
        if pers < min_pers:
            return
        pix = np.array(members[root])
        pix = pix[Ff[pix] >= max(level, b_ / 2)]
        el = elong(pix)
        sc = pers * min(el, 6.0)
        if sc > best[0]:
            best[0], best[1] = sc, el

    for v in order:
        on[v] = True
        birth[v] = Ff[v]
        members[v] = [v]
        y, x = divmod(v, n)
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < n and 0 <= xx < n:
                u = yy * n + xx
                if not on[u]:
                    continue
                a, b = uf.find(v), uf.find(u)
                if a == b:
                    continue
                if birth[a] < birth[b] or (birth[a] == birth[b] and len(members[a]) < len(members[b])):
                    a, b = b, a                       # a older (higher birth); b dies at level F[v]
                score(b, Ff[v])
                uf.p[b] = a
                members[a].extend(members.pop(b))
    for r in list(members):                            # classes still alive at level 0
        if uf.find(r) == r:
            score(r, 0.0)
    best_h0, best_el = best
    # H1 ring: sublevel filtration; centre region (R < RMIN) seeded at -inf, outside (R > RMAX) at -inf as well but
    # a separate root; the level at which they join is the ring bottleneck.
    G = np.where(p.ann, p.S, 0.0).ravel().copy()
    core = (p.R < RMIN_AS).ravel()
    outer = (p.R > RMAX_AS).ravel() | np.isin(np.arange(n * n), [0])
    G[core] = -np.inf
    G[outer] = -np.inf
    order2 = np.argsort(G, kind="stable")
    uf2 = UF(n * n)
    on2 = np.zeros(n * n, bool)
    c0 = int(np.flatnonzero(core)[0]) if core.any() else None
    o0 = int(np.flatnonzero(outer)[0])
    ring = 0.0
    for v in order2:
        on2[v] = True
        y, x = divmod(v, n)
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < n and 0 <= xx < n and on2[yy * n + xx]:
                a, b = uf2.find(v), uf2.find(yy * n + xx)
                if a != b:
                    uf2.p[b] = a
        if c0 is not None and on2[c0] and on2[o0] and uf2.find(c0) == uf2.find(o0):
            ring = float(G[v])
            break
    return {"s4_h0_tang": best_h0, "s4_h0_elong": best_el, "s4_ring": max(ring, 0.0)}


# ============================================================================ S5: source-plane compactness
def sie_alpha(x, y, theta_e, q, phi):
    """SIE deflection (Keeton 2001 form, intermediate-axis normalisation); SIS for q -> 1."""
    if q > 0.999:
        r = np.hypot(x, y) + 1e-12
        return theta_e * x / r, theta_e * y / r
    c, s = np.cos(phi), np.sin(phi)
    xp, yp = c * x + s * y, -s * x + c * y
    b = theta_e * np.sqrt(q)
    psi = np.sqrt(q * q * xp * xp + yp * yp) + 1e-12
    f = np.sqrt(1 - q * q)
    axp = b / f * np.arctan(f * xp / psi)
    ayp = b / f * np.arctanh(np.clip(f * yp / psi, -0.999999, 0.999999))
    return c * axp - s * ayp, s * axp + c * ayp


S5_TE = np.arange(0.3, 3.05, 0.1)
S5_Q = (1.0, 0.7)
S5_PHI = np.arange(4) * np.pi / 4


def s5(p, thresh=2.5, cell_as=0.05):
    """Ray-trace residual pixels above threshold to the source plane over an SIE grid (centred on the host).
    s5_multi: max over models of the S/N-weighted overlap between the source-plane footprints of DIFFERENT image
      segments (sqrt of the cross term, S/N units): multiple images of one source collapse onto one place.
    s5_comp: max over models of the effective-area compression (image area / source-plane area).
    s5_entropy_gain: Shannon entropy drop (bits) of the source-plane flux histogram, best model vs identity."""
    m = p.ann & (p.S > thresh)
    lab, nl = ndimage.label(m)
    sizes = ndimage.sum(np.ones_like(p.S), lab, index=np.arange(1, nl + 1)) if nl else []
    keep = [k + 1 for k, s_ in enumerate(sizes) if s_ >= 4]
    if not keep:
        return {"s5_multi": 0.0, "s5_comp": 0.0, "s5_entropy_gain": 0.0, "s5_theta_e": None, "s5_nseg": 0}
    sel = np.isin(lab, keep)
    x, y = p.dx[sel], p.dy[sel]
    w = p.S[sel] - thresh
    seg = lab[sel]
    _, segi = np.unique(seg, return_inverse=True)
    nseg = segi.max() + 1
    half = RMAX_AS
    nb = int(2 * half / cell_as)

    def hist(bx, by, wt):
        ix = np.clip(((bx + half) / cell_as).astype(int), 0, nb - 1)
        iy = np.clip(((by + half) / cell_as).astype(int), 0, nb - 1)
        return ix * nb + iy

    def ent(cid, wt):
        h = np.bincount(cid, wt, minlength=nb * nb)
        h = h[h > 0] / wt.sum()
        return float(-(h * np.log2(h)).sum()), float(1.0 / (h * h).sum())

    e0, a0 = ent(hist(x, y, w), w)
    best_m, best_c, best_e, best_te = 0.0, 0.0, 0.0, None
    for q in S5_Q:
        for phi in (S5_PHI if q < 1 else (0.0,)):
            for te in S5_TE:
                ax, ay = sie_alpha(x, y, te, q, phi)
                cid = hist(x - ax, y - ay, w)
                if nseg > 1:
                    H = np.zeros((nseg, nb * nb))
                    np.add.at(H, (segi, cid), w)
                    tot = H.sum(0)
                    cross = float((tot * tot).sum() - (H * H).sum())
                    if cross > best_m:
                        best_m, best_te = cross, te
                e1, a1 = ent(cid, w)
                best_c = max(best_c, a0 / max(a1, 1e-9))
                best_e = max(best_e, e0 - e1)
    return {"s5_multi": float(np.sqrt(max(best_m, 0.0))), "s5_comp": best_c, "s5_entropy_gain": best_e,
            "s5_theta_e": best_te, "s5_nseg": int(nseg)}


# ============================================================================ S6: counter-image parity / SB / colour
def s6(p, thresh=2.5):
    """Arc segment A = the annulus segment (S > thresh, >= 4 px) with the largest aperture S/N. Counter-image B =
    the S/N peak in the opposite sector (angle A + pi +- 45 deg, R <= max(R_A, 1") + 0.5"), measured in a
    1-FWHM aperture (forced, so every host gets a value). Features:
      s6_snA, s6_snB          aperture S/N (stack S/N map; sum / sqrt(N / beam), beam = 4 pi sigma^2)
      s6_col_p                chi2 p-value of B's 5-band fluxes against a scaled copy of A's (lensing is achromatic);
                              variance x 4 for correlated noise (UNVERIFIED factor)
      s6_sb_lnratio           ln(peak S/N of B / peak S/N of A): surface-brightness conservation (PSF-blurred; rough)
      s6_parity               corr(B radial profile, A profile flipped) - corr(B, A unflipped)
    s6_score = sqrt(snA+ snB+) / max(1, colour chi2 / 4) x exp(-|SB lnratio| / 2)."""
    from scipy.stats import chi2 as CH
    out = {"s6_score": 0.0, "s6_snA": 0.0, "s6_snB": 0.0, "s6_col_p": None, "s6_sb_lnratio": None, "s6_parity": None}
    m = p.ann & (p.S > thresh)
    lab, nl = ndimage.label(m)
    if nl == 0:
        return out
    beam = 4 * np.pi * p.sig["stack"] ** 2
    idx = np.arange(1, nl + 1)
    npx = ndimage.sum(np.ones_like(p.S), lab, idx)
    ssum = ndimage.sum(p.S, lab, idx)
    sn = np.where(npx >= 4, ssum / np.sqrt(np.maximum(npx, 1) * beam), 0.0)
    a = int(np.argmax(sn))
    if sn[a] <= 0:
        return out
    mA = lab == a + 1
    thA = np.angle(np.exp(1j * p.TH[mA]).mean())
    rA = float(np.median(p.R[mA]))
    dth = np.angle(np.exp(1j * (p.TH - thA - np.pi)))
    sect = p.ann & (np.abs(dth) <= np.pi / 4) & (p.R <= max(rA, 1.0) + 0.5) & ~ndimage.binary_dilation(mA, iterations=3)
    out["s6_snA"] = float(sn[a])
    if sect.sum() < 10:
        return out
    j = np.argmax(np.where(sect, p.S, -np.inf))
    yb, xb = divmod(int(j), p.n)
    fw = 2.355 * p.sig["stack"]
    mB = (np.hypot(np.arange(p.n)[None, :] - xb, np.arange(p.n)[:, None] - yb) <= fw) & p.ann
    snB = float(p.S[mB].sum() / np.sqrt(mB.sum() * beam))
    out["s6_snB"] = snB
    FA, FB, VA, VB = [], [], [], []
    for k in range(5):
        e = np.where(np.isfinite(p.err[k]), p.err[k], 0.0)
        FA.append(p.res[k][mA].sum()), FB.append(p.res[k][mB].sum())
        VA.append((e[mA] ** 2).sum() * 4), VB.append((e[mB] ** 2).sum() * 4)
    FA, FB, VA, VB = map(np.array, (FA, FB, VA, VB))
    ks = np.linspace(0.02, 5, 250)
    c2 = float(min(((FB - k * FA) ** 2 / (VB + k * k * VA + 1e-30)).sum() for k in ks))
    pcol = float(CH.sf(c2, 4))
    lnr = float(np.log(max(p.S[yb, xb], 0.1) / max(p.S[mA].max(), 0.1)))

    def prof(mask, rc):
        rr = p.R[mask] - rc
        i_ = np.clip(((rr + 0.4) / 0.8 * 12).astype(int), 0, 11)
        pr = np.bincount(i_, p.S[mask], minlength=12) / np.maximum(np.bincount(i_, minlength=12), 1)
        return pr - pr.mean()
    rB = float(p.R[yb, xb])
    near = lambda c, th: p.ann & (np.abs(p.R - c) <= 0.4) & (np.abs(np.angle(np.exp(1j * (p.TH - th)))) <= 0.3)
    pa_, pb_ = prof(near(rA, thA) & (p.S > 0), rA), prof(near(rB, p.TH[yb, xb]), rB)
    nrm = np.linalg.norm(pa_) * np.linalg.norm(pb_) + 1e-12
    par = float((np.dot(pa_[::-1], pb_) - np.dot(pa_, pb_)) / nrm)
    out.update(s6_col_p=pcol, s6_sb_lnratio=lnr, s6_parity=par,
               s6_score=float(np.sqrt(max(sn[a], 0) * max(snB, 0)) / max(1.0, c2 / 4) * np.exp(-abs(lnr) / 2)))
    return out


# ============================================================================ S7: wavelet scattering
def morlet_bank(shape, J=3, L=4, xi0=3 * np.pi / 4, sigma0=0.8):
    """Fourier-domain Morlet-like (Gabor minus DC) filters on a periodic grid; orientation l*pi/L, scale 2^j."""
    ny, nx = shape
    ky = np.fft.fftfreq(ny) * 2 * np.pi
    kx = np.fft.fftfreq(nx) * 2 * np.pi
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    bank = {}
    for j in range(J):
        s = sigma0 * 2 ** j
        xi = xi0 / 2 ** j
        for l in range(L):
            t = l * np.pi / L
            cx, cy = xi * np.cos(t), xi * np.sin(t)
            g = np.exp(-0.5 * s * s * ((KX - cx) ** 2 + (KY - cy) ** 2))
            g0 = np.exp(-0.5 * s * s * (KX ** 2 + KY ** 2)) * np.exp(-0.5 * s * s * (cx * cx + cy * cy))
            bank[(j, l)] = g - g0
    phi = np.exp(-0.5 * (sigma0 * 2 ** J) ** 2 * (KX ** 2 + KY ** 2))
    return bank, phi


_BANK = {}


def s7(p, J=3, L=4):
    """Scattering coefficients of the polar-unwrapped stack S/N map (rows = radius, columns = angle; periodic in
    angle, zero-padded in radius). Orientation l=0 oscillates along the angle axis, so it responds to RADIAL
    structure; l=L/2 oscillates along radius and responds to TANGENTIAL (arc-like) structure.
    Returns all first-order S1[j,l] and second-order S2[j1,l1,j2,l2] (j2>j1) means, and the training-free score
    s7_tang_ratio = sum_j S1[j,L/2] / sum_j S1[j,0]."""
    P, _, _ = p.polar()
    X = np.zeros((P.shape[0] * 2, P.shape[1]))
    X[:P.shape[0]] = P
    key = X.shape
    if key not in _BANK:
        _BANK[key] = morlet_bank(X.shape, J, L)
    bank, phi = _BANK[key]
    FX = np.fft.fft2(X)
    sl = slice(0, P.shape[0])
    out = {}
    U1 = {}
    for (j, l), g in bank.items():
        u = np.abs(np.fft.ifft2(FX * g))
        U1[(j, l)] = u
        out["s7_1_%d_%d" % (j, l)] = float(u[sl].mean())
    for (j1, l1), u in U1.items():
        Fu = np.fft.fft2(u)
        for (j2, l2), g in bank.items():
            if j2 > j1:
                out["s7_2_%d%d_%d%d" % (j1, l1, j2, l2)] = float(np.abs(np.fft.ifft2(Fu * g))[sl].mean())
    t = sum(out["s7_1_%d_%d" % (j, L // 2)] for j in range(J))
    r = sum(out["s7_1_%d_0" % j] for j in range(J))
    out["s7_tang_ratio"] = float(t / max(r, 1e-9))
    out["s7_tang_excess"] = float(t - r)
    return out


ALL = {"S1": s1, "S2": s2, "S3": s3, "S4": s4, "S5": s5, "S6": s6, "S7": s7}
