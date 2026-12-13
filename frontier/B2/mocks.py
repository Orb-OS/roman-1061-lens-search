"""Seeded split and mock-field construction for B2 (fixed before any held-out cell is scored).

Split (PREDECLARATION_B1_B2.md, B2): training hosts from 054m53x60y62/61y61/62y57; evaluation hosts from
054m53x61y65/62y63/63y57/63y64. Host pool of a cell = v1 hosts (cell.select_hosts, 4" cutout inside the cell) whose
baseline statistic ran (status 0) and that lie >= 8" from every catalogued lens (field_controls.load_known).

Evaluation mock (rate r, index j): seeded by (SEED_EVAL, rate index, j).
  * M = size of the pooled evaluation host list; M host slots drawn WITH replacement (bootstrap) from that pool;
  * N = round(r * M) distinct slots receive a lens (fresh injection draw per slot, never reused across mocks);
  * mock theta_E median mu_j ~ U(0.7, 1.4)"; each lens theta_E ~ lognormal(mu_j, 0.4) truncated to 0.5-2.5";
  * injection = inject_v3.draw (SIE + shear, source F146 AB U(21.5, 25), L003345 SED + tilt) via inject_v2.render,
    partner-cell empirical PSF (b2core.PSF_PARTNER), into the real held-out host.
Training bank: K_BANK injections per training-pool host, theta_E log-uniform 0.5-2.5" (proposal, reweighted to any
lognormal by importance weights), seeded by (SEED_BANK, cell index, host index, k).
"""
import json
from pathlib import Path

import numpy as np

import b2core as B

RATES = (0.0, 0.005, 0.01, 0.02, 0.05)
N_EVAL_PER_RATE = 50
MU_RANGE = (0.7, 1.4)
K_BANK = 4
SEED_EVAL = 20261213
SEED_BANK = 1212
SEED_LOCO = 777


def load_base(cell):
    """Host table + status (base2_<cell>.npz) and per-host geometry-passing segments (base2_<cell>_segs.json)."""
    b = dict(np.load(B.WORK / ("base2_%s.npz" % cell)))
    b["segs"] = json.loads((B.WORK / ("base2_%s_segs.json" % cell)).read_text())
    return b


def pool_mask(base):
    return (base["status"] == 0) & (base["known_d_as"] >= B.KNOWN_EXCL_AS)


def bank_jobs(cell):
    """Training-bank job list for one TRAINING cell."""
    assert cell in B.TRAIN_CELLS
    base = load_base(cell)
    ci = B.ALL_CELLS.index(cell)
    jobs = []
    for i in np.nonzero(pool_mask(base))[0]:
        for k in range(K_BANK):
            ss = np.random.SeedSequence([SEED_BANK, ci, int(i), k])
            r = np.random.default_rng(ss)
            te = float(np.exp(r.uniform(np.log(B.TE_RANGE[0]), np.log(B.TE_RANGE[1]))))
            seed = int(ss.generate_state(1)[0])
            jobs.append({"id": "bank_%s_%d_%d" % (cell, i, k), "hidx": int(i), "theta_e": te, "seed": seed})
    return jobs


def eval_pool(bases):
    """[(cell, hidx, mag)] over the evaluation cells, in a fixed order."""
    out = []
    for c in B.EVAL_CELLS:
        b = bases[c]
        for i in np.nonzero(pool_mask(b))[0]:
            out.append((c, int(i), float(b["mag"][i])))
    return out


def eval_mock_specs(pool):
    """All evaluation mocks: list of dicts {rate, j, mu, slots: [pool index]*M, lens: {slot: (te, seed)}}."""
    M = len(pool)
    specs = []
    for ri, r in enumerate(RATES):
        for j in range(N_EVAL_PER_RATE):
            ss = np.random.SeedSequence([SEED_EVAL, ri, j])
            g = np.random.default_rng(ss)
            slots = g.integers(0, M, M)
            mu = float(g.uniform(*MU_RANGE))
            N = int(round(r * M))
            lens_slots = g.choice(M, N, replace=False) if N else np.array([], int)
            lens = {}
            for s in lens_slots:
                te = B.draw_te(g, mu)
                lens[int(s)] = (te, int(g.integers(0, 2 ** 62)))
            specs.append({"rate": r, "ri": ri, "j": j, "mu": mu, "N": N, "slots": slots, "lens": lens})
    return specs


def eval_jobs(pool, specs):
    """Per-cell injection job lists for the evaluation mocks (one job per lensed slot)."""
    jobs = {c: [] for c in B.EVAL_CELLS}
    for sp in specs:
        for s, (te, seed) in sp["lens"].items():
            c, i, _ = pool[sp["slots"][s]]
            jobs[c].append({"id": "ev_%d_%d_%d" % (sp["ri"], sp["j"], s), "hidx": i, "theta_e": te, "seed": seed})
    return jobs


def write_jobs(jobs, path):
    Path(path).write_text("".join(json.dumps(j) + "\n" for j in jobs))


def read_results(path):
    return {r["id"]: r for r in (json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())}
