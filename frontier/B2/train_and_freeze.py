"""Training stage (training cells only) and freeze.

1. Load training baselines and the training injection bank.
2. Choose S_SYS (the only tuned estimator constant) by leave-one-training-cell-out mocks: for each training cell c,
   q0 and q1 come from the other two cells and mocks are built from cell c (bootstrap M = pool size of c; rates 0,
   1%, 2%, 5%; N_LOCO mocks each; lensed hosts drawn from c's bank by importance weight for the mock's mu).
   Rule (fixed here before it runs): the smallest S_SYS in S_SYS_GRID with pooled null 95%-exclusion rate <= 5% and
   pooled 68% coverage (r > 0) >= 68%; if none qualifies, the largest.
3. Fit the final model on all three training cells with that S_SYS, write frozen_model.json and FREEZE.json (sha256
   of the model and of every B2 source file). run_cell.py refuses held-out cells until FREEZE.json exists.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2core as B       # noqa: E402
import estimator as E    # noqa: E402
import mocks as MK       # noqa: E402
import numpy as np       # noqa: E402

N_LOCO = 30
LOCO_RATES = (0.0, 0.01, 0.02, 0.05)


def training_data():
    nulls, banks = {}, {}
    for c in B.TRAIN_CELLS:
        b = MK.load_base(c)
        pm = MK.pool_mask(b)
        A, R = E.features([b["segs"][i] for i in np.nonzero(pm)[0]])
        nulls[c] = (b["mag"][pm], A, R)
        res = MK.read_results(B.WORK / ("bank2_%s.jsonl" % c))
        rs = [r for r in res.values() if r["status"] == 0]
        bA, bR = E.features([r["segs"] for r in rs])
        banks[c] = (np.array([b["mag"][r["hidx"]] for r in rs]), bA, bR, np.array([r["theta_e"] for r in rs]))
    return nulls, banks


def cat(parts):
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(len(parts[0])))


def loco_mock(rng, null, bank, r):
    mag, A, R = null
    M = len(mag)
    N = int(round(r * M))
    mu = float(rng.uniform(*MK.MU_RANGE))
    idx = rng.integers(0, M, M - N)
    m_, A_, R_ = mag[idx], A[idx], R[idx]
    if N:
        w = E.te_weights(bank[3], mu)
        li = rng.choice(len(w), N, replace=False, p=w / w.sum())
        m_, A_, R_ = np.concatenate([m_, bank[0][li]]), np.concatenate([A_, bank[1][li]]), np.concatenate([R_, bank[2][li]])
    return E.counts(m_, A_, R_), N, mu


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def choose_s(table):
    """Amended rule (freeze v2, before any held-out scoring): the smallest S_SYS meeting null_excl <= 0.05 and
    cov68 >= 0.68; if none does, the S_SYS minimising max(null_excl - 0.05, 0) + |cov68 - 0.68| (ties: smaller).
    Freeze v1's fallback ('the largest') assumed larger S_SYS is more conservative; its own LOCO table showed the
    opposite (S_SYS = 1: null_excl 0.39, cov68 0.20), so it was superseded before the held-out cells were touched."""
    ok = [t for t in table if t["null_excl"] <= 0.05 and t["cov68"] >= 0.68]
    if ok:
        return ok[0]["s_sys"]
    return min(table, key=lambda t: (max(t["null_excl"] - 0.05, 0) + abs(t["cov68"] - 0.68), t["s_sys"]))["s_sys"]


def main():
    B.set_low_priority()
    t0 = time.time()
    nulls, banks = training_data()
    if len(sys.argv) > 1 and sys.argv[1] == "--reuse-loco":       # reuse the LOCO table of a superseded freeze
        prev = json.loads(Path(sys.argv[2]).read_text())
        finish(nulls, banks, prev["loco_table"], t0, superseded=(sys.argv[2], sha(sys.argv[2])))
        return
    table = []
    for s in E.S_SYS_GRID:
        rows = []
        for ci, c in enumerate(B.TRAIN_CELLS):
            others = [o for o in B.TRAIN_CELLS if o != c]
            model = E.build_model(cat([nulls[o] for o in others]), cat([banks[o] for o in others]), s)
            for ri, r in enumerate(LOCO_RATES):
                rng = np.random.default_rng([MK.SEED_LOCO, ci, ri])
                for j in range(N_LOCO):
                    cnt, N, mu = loco_mock(rng, nulls[c], banks[c], r)
                    e = E.estimate(model, cnt)
                    rows.append({"cell": c, "r": r, "N": N, "cov68": e["lo68"] <= N <= e["hi68"],
                                 "pull": (e["N_hat"] - N) / max(e["sigma"], 1e-9), "excl0": e["excl0_95"]})
        nul = [x for x in rows if x["r"] == 0]
        pos = [x for x in rows if x["r"] > 0]
        ent = {"s_sys": s, "null_excl": float(np.mean([x["excl0"] for x in nul])),
               "cov68": float(np.mean([x["cov68"] for x in pos])),
               "median_pull": float(np.median([x["pull"] for x in pos])),
               "power_2pc": float(np.mean([x["excl0"] for x in rows if x["r"] == 0.02])),
               "per_cell": {c: {"null_excl": float(np.mean([x["excl0"] for x in nul if x["cell"] == c])),
                                "cov68": float(np.mean([x["cov68"] for x in pos if x["cell"] == c]))} for c in B.TRAIN_CELLS}}
        table.append(ent)
        print(json.dumps(ent), flush=True)
    finish(nulls, banks, table, t0)


def finish(nulls, banks, table, t0, superseded=None):
    chosen = choose_s(table)
    model = E.build_model(cat([nulls[c] for c in B.TRAIN_CELLS]), cat([banks[c] for c in B.TRAIN_CELLS]), chosen)
    mp = B.HERE / "frozen_model.json"
    mp.write_text(json.dumps({"binning": E.binning_record(), "model": E.model_to_json(model)}))
    srcs = ["b2core.py", "estimator.py", "mocks.py", "run_cell.py", "train_and_freeze.py"]
    freeze = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "s_sys_chosen": chosen, "s_sys_rule": choose_s.__doc__.split("\n")[0] + " ... (see choose_s)",
              "supersedes": ({"file": superseded[0], "sha256": superseded[1],
                              "reason": "v1 fallback 'largest S_SYS' chose the worst LOCO value; amended before any held-out scoring"}
                             if superseded else None),
              "loco_table": table, "n_loco_per_rate": N_LOCO, "loco_rates": LOCO_RATES,
              "training_hosts": {c: int(len(nulls[c][0])) for c in B.TRAIN_CELLS},
              "bank_injections": {c: int(len(banks[c][0])) for c in B.TRAIN_CELLS},
              "sha256": {"frozen_model.json": sha(mp), **{f: sha(B.HERE / f) for f in srcs}},
              "predeclaration_sha256": sha(B.HERE.parent / "PREDECLARATION_B1_B2.md"),
              "seconds": time.time() - t0}
    (B.HERE / "FREEZE.json").write_text(json.dumps(freeze, indent=1))
    print("FROZEN s_sys=%s" % chosen)


if __name__ == "__main__":
    main()
