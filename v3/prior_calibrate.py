"""Rule P1: freeze the v3 lens-host prior (PREDECLARATION_v3.md) from the field host features and the ECLIPSE hosts.

Field population: hostprior.py output for cells whose five PSFs are all empirical (cells on Gaussian fallback PSFs
are dropped: colours there are not cross-convolved with stellar PSFs). ECLIPSE hosts: known_v3.py --prior-only
records (grade A/B/C, extended hosts only; v3 never scans a non-extended row).

  python prior_calibrate.py --field FIELD.jsonl --field-log FIELD.log --ecl ECL.jsonl --out FROZEN.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hostprior as HP     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", required=True)
    ap.add_argument("--field-log", required=True)
    ap.add_argument("--ecl", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gauss = {l.split()[0] for l in Path(a.field_log).read_text().splitlines() if "gaussian" in l}
    rows = [json.loads(l) for l in Path(a.field).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["cell"] not in gauss]
    ecl = [json.loads(l) for l in Path(a.ecl).read_text().splitlines() if l.strip()]
    ecl = [e for e in ecl if e.get("status") == "prior_only" and e.get("is_extended")]
    erow = [dict(e["prior_features"], id=e["id"], grade=e["grade"]) for e in ecl]
    F, E = HP.arrays(rows), HP.arrays(erow)
    chosen, mean, tops, loo = HP.choose_weights(F, E)
    st = HP.standardiser(F)
    fs = HP.score(F, st, HP.WEIGHTS[chosen])
    es = HP.score(E, st, HP.WEIGHTS[chosen])
    ab = [i for i, e in enumerate(erow) if e["grade"] in ("A", "B")]
    out = {"rule": "P1", "chosen": chosen, "weights": HP.WEIGHTS[chosen], "standardiser": st,
           "field_cells": sorted({r["cell"] for r in rows}), "field_cells_dropped_gaussian_psf": sorted(gauss),
           "n_field": len(rows), "field_scores_sorted": sorted(float(v) for v in fs),
           "menu_mean_top_fraction": mean,
           "ecl": [{"id": e["id"], "grade": e["grade"], "features": {k: e.get(k) for k in ("m146", "c1", "c2", "r50")},
                    "score": float(s), "top_fraction": HP.percentile_in(fs, s),
                    "loo_top_fraction": loo[i]["top_fraction"], "loo_chosen": loo[i]["chosen"]}
                   for i, (e, s) in enumerate(zip(erow, es))]}
    for key, sel in (("all", range(len(erow))), ("AB", ab)):
        t = [out["ecl"][i]["top_fraction"] for i in sel]
        tl = [out["ecl"][i]["loo_top_fraction"] for i in sel]
        out["summary_" + key] = {"n": len(t), "in_top10": int(sum(v < 0.10 for v in t)),
                                 "in_top25": int(sum(v < 0.25 for v in t)),
                                 "loo_in_top10": int(sum(v < 0.10 for v in tl)),
                                 "loo_in_top25": int(sum(v < 0.25 for v in tl))}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("chosen", chosen, "menu mean top-fraction", json.dumps({k: round(v, 3) for k, v in mean.items()}))
    for e in out["ecl"]:
        print(e["id"], e["grade"], {k: (round(v, 2) if v is not None else None) for k, v in e["features"].items()},
              "top %.3f  LOO top %.3f (%s)" % (e["top_fraction"], e["loo_top_fraction"], e["loo_chosen"]))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("summary")}))


if __name__ == "__main__":
    main()
