"""Write injection job lists. usage: python -I make_jobs.py bank | eval
bank: training-bank jobs for the three training cells (needs their baselines).
eval: evaluation-mock specs and per-cell jobs (needs FREEZE.json and the held-out baselines)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2core as B   # noqa: E402
import mocks as MK   # noqa: E402

what = sys.argv[1]
if what == "bank":
    for c in B.TRAIN_CELLS:
        jobs = MK.bank_jobs(c)
        MK.write_jobs(jobs, B.WORK / ("jobs_bank_%s.jsonl" % c))
        print(c, len(jobs))
elif what == "eval":
    assert (B.HERE / "FREEZE.json").exists()
    bases = {c: MK.load_base(c) for c in B.EVAL_CELLS}
    pool = MK.eval_pool(bases)
    specs = MK.eval_mock_specs(pool)
    jobs = MK.eval_jobs(pool, specs)
    for c, j in jobs.items():
        MK.write_jobs(j, B.WORK / ("jobs_eval_%s.jsonl" % c))
        print(c, len(j))
    print("pool M =", len(pool), "mocks =", len(specs))
