"""Detector v3 output: ONE calibrated ensemble score per host (Ops, 11 Dec; research addition N3). No stacked AND-gates.

Members (features of one run_v3 / known_v3 record; every one is computed on the same pixels):
  v1     log1p(max arc S/N) and passes_v1 (calibration/cuts.json)
  v2     ONLY the v2.2 D7 multi-start ensemble (amendment A-2): median Delta BIC (signed log1p), median counter-image
         LLR, log median theta_E, stability (fraction of jitter runs with Delta BIC > 0), 'gated' indicator; never
         single-start Delta BIC
  sigs   pixel signatures S2 (s2_tang_sn) and S4 (s4_h0_tang), frozen signatures/sigs.py, via add_sigs_v3.py
         (amendment A-2; S5 and S7 excluded)
  v3     cd_mf_sn (signed: + bluer, - redder than the host), |cd_mf_sn| and cd_seg_abs_sn (TWO-SIDED colour channel),
         missing indicator when v2 screened the host
  rival  LENS_PREFERRED / RING_PREFERRED indicators (PORT_NOTES R3: the rival gate demotes and annotates, it never
         deletes, so it enters as a FEATURE, not a veto)
  cnn    slot: a record field 'cnn_logit' is used if every record has it (none do yet)
  prior  the lens-host prior enters as a FIXED log density-ratio term, not a fitted coefficient: injection hosts are
         drawn from the prior top 25% by design, so a fitted prior coefficient would learn the sampling design, not
         lens physics. term = log f(t), t = the host's prior top-fraction, f = truncated exponential on [0, 1] fitted
         by maximum likelihood to the ECLIPSE hosts' LEAVE-ONE-OUT top-fractions (prior_frozen.json).

Model (predeclared, PREDECLARATION_v3.md A7):
  1. stack: L2-regularised logistic regression (lambda = 1 on robust-standardised features, intercept unpenalised,
     classes balanced) fitted on the 'fit' third (injections inj + inj_real vs null_top; null_all is excluded from
     fitting because it is drawn from outside the scanned population);
  2. calibration: Platt (1-D logistic on the stack logit) on the 'calib' third, then + the prior term;
  3. baseline (Fogliardi et al. 2026 style logit-mean): each of v1 / v2 / v3 scalar members Platt-calibrated on 'fit',
     mean of the logits, Platt on 'calib', + the prior term;
  4. operating threshold: on 'calib', the lowest score at which the calib non-lens rate (null_top + null_all) is
     <= 2%; the stack is used unless the logit-mean has higher calib recall on the real-like injections (inj_real) at
     its own threshold (ties -> stack);
  5. posterior for display: the calibrated odds shifted to a real lens prevalence PREVALENCE (1e-3, UNVERIFIED) from
     the calib class balance. Ranking and thresholds do not depend on it.
numpy + scipy only.
"""
import json

import numpy as np
from scipy.optimize import minimize

LAM = 1.0
FAR_MAX = 0.02
PREVALENCE = 1e-3
POS = ("inj", "inj_real")
NULLS = ("null_top", "null_all")


def _get(d, *path, default=None):
    for k in path:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
    return default if d is None else d


def slog(v):
    return float(np.sign(v) * np.log1p(abs(v)))


def features(rec):
    """Named features of one record (res = v3core.cascade output)."""
    res = rec["res"]
    s1 = res.get("stage1") or {}
    v3 = s1.get("v3") or {}
    e = res.get("ensemble") or {}
    ok = s1.get("status") == "ok" and not s1.get("screened", True)
    f = {}
    f["v1_sn"] = float(np.log1p(max(_get(rec, "v1", "max_sn_int", default=0.0), 0.0)))
    f["v1_pass"] = float(bool(_get(rec, "v1", "passes_v1", default=False)))
    # v2 only through the D7 multi-start ensemble (amendment A-2): never single-start Delta BIC
    g = bool(res.get("gated")) and e.get("score") is not None
    f["v2_gated"] = float(g)
    f["v2_ens"] = slog(e["score"]) if g else 0.0
    f["v2_llr"] = float(np.clip(e.get("counter_llr") or 0.0, -20, 20)) if g else 0.0
    f["v2_logte"] = float(np.log(e["theta_e"])) if g and e.get("theta_e") else 0.0
    sc = [v for v in (e.get("scores") or []) if v is not None] if g else []
    f["v2_stab"] = float(np.mean([v > 0 for v in sc])) if sc else 0.0
    cd = v3.get("cd_mf_sn")
    f["cd_miss"] = float(cd is None)
    f["cd_mf"] = float(np.clip(cd, -50, 50)) if cd is not None else 0.0
    f["cd_abs"] = float(min(abs(cd), 50)) if cd is not None else 0.0
    f["cd_seg_abs"] = float(min(v3.get("cd_seg_abs_sn") or 0.0, 50))
    rv = _get(v3, "rival", "result")
    f["rival_lens"] = float(rv == "LENS_PREFERRED")
    f["rival_ring"] = float(rv == "RING_PREFERRED")
    sg = rec.get("sigs") or {}
    for k, name in (("s2", "s2_tang_sn"), ("s4", "s4_h0_tang")):
        v = sg.get(name)
        f[k] = float(np.clip(v, -50, 50)) if v is not None and np.isfinite(v) else 0.0
    f["sig_miss"] = float(not sg or sg.get("s2_tang_sn") is None)
    if rec.get("cnn_logit") is not None:
        f["cnn"] = float(rec["cnn_logit"])
    return f


MEMBERS = {"v1": "v1_sn", "v2": "v2_ens", "v3": "cd_abs", "s2": "s2", "s4": "s4"}       # scalar members of the logit-mean baseline


# ------------------------------------------------------------------------------------------------ prior term
def fit_prior_lambda(loo_tops):
    """MLE of lambda for f(t) = lam exp(-lam t) / (1 - exp(-lam)) on [0, 1] (lam -> 0 is uniform)."""
    t = np.clip(np.asarray(loo_tops, float), 0, 1)

    def nll(l):
        l = float(l[0])
        if abs(l) < 1e-6:
            return 0.0
        return -(len(t) * np.log(l / (1 - np.exp(-l))) - l * t.sum())
    r = minimize(nll, [1.0], bounds=[(-20, 50)])
    return float(r.x[0])


def prior_term(top_frac, lam):
    t = float(np.clip(top_frac, 0, 1))
    if abs(lam) < 1e-6:
        return 0.0
    return float(np.log(lam / (1 - np.exp(-lam))) - lam * t)


# ------------------------------------------------------------------------------------------------ logistic
def _logit_fit(X, y, lam, w=None):
    n, k = X.shape
    w = np.ones(n) if w is None else w
    Xb = np.hstack([X, np.ones((n, 1))])
    pen = np.r_[np.full(k, lam), 0.0]

    def f(b):
        z = Xb @ b
        ll = w * (y * z - np.logaddexp(0, z))
        return -ll.sum() + 0.5 * (pen * b * b).sum(), -(Xb.T @ (w * (y - 1 / (1 + np.exp(-z))))) + pen * b
    r = minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B")
    return r.x


def _balanced(y):
    y = np.asarray(y, float)
    n1, n0 = max(y.sum(), 1), max((1 - y).sum(), 1)
    return np.where(y > 0, len(y) / (2 * n1), len(y) / (2 * n0))


def platt(s, y):
    b = _logit_fit(np.asarray(s, float)[:, None], np.asarray(y, float), 1e-6, _balanced(y))
    return float(b[0]), float(b[1])


class Ensemble:
    def __init__(self, names, med, scale, coef, platt_stack, platt_members, platt_mean, lam_prior, use, thr, balance):
        self.names, self.med, self.scale, self.coef = names, med, scale, coef
        self.platt_stack, self.platt_members, self.platt_mean = platt_stack, platt_members, platt_mean
        self.lam_prior, self.use, self.thr, self.balance = lam_prior, use, thr, balance

    def _x(self, rec):
        f = features(rec)
        return (np.array([f.get(n, 0.0) for n in self.names]) - self.med) / self.scale, f

    def stack_logit(self, rec):
        x, _ = self._x(rec)
        return float(x @ self.coef[:-1] + self.coef[-1])

    def mean_logit(self, rec):
        f = features(rec)
        return float(np.mean([a * f[c] + b for m, c in MEMBERS.items() for a, b in [self.platt_members[m]]]))

    def score(self, rec, top_frac, which=None):
        """Calibrated log-odds (calib class balance) + prior term. which: 'stack' | 'mean' | None (chosen)."""
        which = which or self.use
        if which == "stack":
            a, b = self.platt_stack
            z = a * self.stack_logit(rec) + b
        else:
            a, b = self.platt_mean
            z = a * self.mean_logit(rec) + b
        return z + prior_term(top_frac, self.lam_prior)

    def posterior(self, score):
        z = score - np.log(self.balance) + np.log(PREVALENCE / (1 - PREVALENCE))
        return float(1 / (1 + np.exp(-z)))

    def detected(self, rec, top_frac, which=None):
        which = which or self.use
        return bool(self.score(rec, top_frac, which) >= self.thr[which])

    def to_json(self):
        return {"names": self.names, "med": self.med.tolist(), "scale": self.scale.tolist(), "coef": self.coef.tolist(),
                "platt_stack": self.platt_stack, "platt_members": self.platt_members, "platt_mean": self.platt_mean,
                "lam_prior": self.lam_prior, "use": self.use, "thr": self.thr, "balance": self.balance,
                "LAM": LAM, "FAR_MAX": FAR_MAX, "PREVALENCE": PREVALENCE}

    @classmethod
    def from_json(cls, d):
        return cls(d["names"], np.array(d["med"]), np.array(d["scale"]), np.array(d["coef"]), tuple(d["platt_stack"]),
                   {k: tuple(v) for k, v in d["platt_members"].items()}, tuple(d["platt_mean"]), d["lam_prior"],
                   d["use"], d["thr"], d["balance"])


def top_frac_of(rec):
    return float(_get(rec, "host", "prior", "top_frac", default=1.0))


def threshold(scores_null, scores_pos=None):
    """Lowest threshold with null rate <= FAR_MAX: just above the k-th highest null score, k = floor(FAR_MAX n)."""
    s = np.sort(np.asarray(scores_null, float))[::-1]
    k = int(np.floor(FAR_MAX * len(s)))
    if len(s) == 0:
        return float("inf")
    return float(np.nextafter(s[k], np.inf)) if k < len(s) else float("-inf")


def fit(train, loo_tops):
    """Fit the ensemble on training records (split by rec['half']: fit / calib / eval)."""
    ok = [r for r in train if _get(r, "res", "stage1", "status") == "ok"]
    fitset = [r for r in ok if r.get("half") == "fit" and r["type"] in POS + ("null_top",)]
    calib = [r for r in ok if r.get("half") == "calib" and r["type"] in POS + NULLS]
    names = sorted(set.intersection(*[set(features(r)) for r in fitset]))
    X = np.array([[features(r)[n] for n in names] for r in fitset])
    y = np.array([float(r["type"] in POS) for r in fitset])
    med = np.median(X, axis=0)
    scale = 1.4826 * np.median(np.abs(X - med), axis=0)
    scale = np.where(scale > 0, scale, np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0))
    coef = _logit_fit((X - med) / scale, y, LAM, _balanced(y))
    pm = {m: platt([features(r)[c] for r in fitset], y) for m, c in MEMBERS.items()}
    lam_p = fit_prior_lambda(loo_tops)
    ens = Ensemble(names, med, scale, coef, (1.0, 0.0), pm, (1.0, 0.0), lam_p, "stack", {}, 1.0)
    yc = np.array([float(r["type"] in POS) for r in calib])
    ens.platt_stack = platt([ens.stack_logit(r) for r in calib], yc)
    ens.platt_mean = platt([ens.mean_logit(r) for r in calib], yc)
    ens.balance = float(max(yc.sum(), 1) / max((1 - yc).sum(), 1))
    rep = {}
    for which in ("stack", "mean"):
        sc = [ens.score(r, top_frac_of(r), which) for r in calib]
        ens.thr[which] = threshold([s for s, r in zip(sc, calib) if r["type"] in NULLS])
        real = [s >= ens.thr[which] for s, r in zip(sc, calib) if r["type"] == "inj_real"]
        far = [s >= ens.thr[which] for s, r in zip(sc, calib) if r["type"] in NULLS]
        rep[which] = {"thr": ens.thr[which], "calib_real_recall": float(np.mean(real)) if real else None,
                      "calib_far": float(np.mean(far)) if far else None, "n_real": len(real), "n_null": len(far)}
    rr = {w: rep[w]["calib_real_recall"] or 0.0 for w in rep}
    ens.use = "mean" if rr["mean"] > rr["stack"] else "stack"
    rep.update(use=ens.use, names=names, coef=dict(zip(names + ["intercept"], [float(c) for c in coef])),
               n_fit=len(fitset), n_fit_pos=int(y.sum()), n_calib=len(calib), n_calib_pos=int(yc.sum()),
               lam_prior=lam_p)
    return ens, rep


def save(ens, rep, path):
    with open(path, "w") as fh:
        json.dump({"model": ens.to_json(), "report": rep}, fh, indent=1)


def load(path):
    d = json.loads(open(path).read())
    return Ensemble.from_json(d["model"]), d["report"]
