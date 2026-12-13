"""Sky overlap between v3's held-out hosts and every object v3's training used (neighbouring skycells overlap by
~200 px, so one galaxy can sit in two cells under two labels). Read-only; changes nothing.

Held-out side: every host the held-out run can sample (the prior_field rows of the held-out cells: run_v3 draws its
null_top / null_all hosts from that table) and, separately, the held-out records written so far.
Training side: every v3 training record (stacker fit / calib / eval; injection hosts, real-like injection hosts,
null_top and null_all) from the training jsonl files, positions from prior_field by (cell, label); and the catalogued
known lenses (ECLIPSE / SIMBAD, field_controls.load_known), whose leave-one-out prior top fractions enter B3.
Match: nearest neighbour within --radius arcsec on the sky (tangent-plane, cos(dec) at the field median).

  python overlap_v3.py --field prior_field.jsonl --train T1.jsonl T2.jsonl --heldout H*.jsonl [--out JSON]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
HELDOUT = ("054m53x61y59", "054m53x61y61", "054m53x62y57", "054m53x63y58")


def rows(files):
    out = []
    for f in files:
        out += [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--heldout", nargs="*", default=[])
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    import field_controls as FCTL
    field = rows([a.field])
    pos = {(r["cell"], int(r["label"])): (float(r["ra"]), float(r["dec"])) for r in field}
    dec0 = float(np.median([r["dec"] for r in field]))

    def xy(p):
        p = np.asarray(p, float).reshape(-1, 2)
        return np.c_[p[:, 0] * np.cos(np.radians(dec0)) * 3600, p[:, 1] * 3600]

    tr = rows(a.train)
    train_cells = sorted({r["cell"] for r in tr})
    tobj = {}
    for r in tr:
        k = (r["cell"], int(r["host"]["label"]))
        tobj.setdefault(k, []).append("%s|%s|%s" % (r["key"], r.get("type"), r.get("half")))
    missing = [k for k in tobj if k not in pos]
    tkeys = [k for k in tobj if k in pos]
    known, kstatus = FCTL.load_known()
    T = cKDTree(xy([pos[k] for k in tkeys]))
    K = cKDTree(xy([(k["ra"], k["dec"]) for k in known]))

    ho_pool = [(r["cell"], int(r["label"])) for r in field if r["cell"] in HELDOUT]
    P = xy([pos[k] for k in ho_pool])
    dT, iT = T.query(P)
    dK, iK = K.query(P)
    pool_hits = [{"heldout": "%s_%d" % h, "train_object": "%s_%d" % tkeys[j], "sep_as": round(float(d), 3),
                  "train_rows": tobj[tkeys[j]]} for h, d, j in zip(ho_pool, dT, iT) if d <= a.radius]
    pool_known = [{"heldout": "%s_%d" % h, "known_id": known[j]["id"], "sep_as": round(float(d), 3)}
                  for h, d, j in zip(ho_pool, dK, iK) if d <= a.radius]
    used = {}
    for r in rows(a.heldout):
        used.setdefault((r["cell"], int(r["host"]["label"])), []).append(r["key"])
    hit_pool = {h["heldout"]: h for h in pool_hits}
    used_hits = [dict(hit_pool["%s_%d" % k], heldout_records=v) for k, v in used.items() if "%s_%d" % k in hit_pool]
    kn_pool = {h["heldout"]: h for h in pool_known}
    used_known = [dict(kn_pool["%s_%d" % k], heldout_records=v) for k, v in used.items() if "%s_%d" % k in kn_pool]
    out = {"radius_as": a.radius, "train_cells": train_cells, "heldout_cells": list(HELDOUT),
           "n_train_objects": len(tkeys), "n_train_rows": len(tr), "train_objects_without_position": missing,
           "n_heldout_pool": len(ho_pool), "heldout_pool_by_cell": dict(Counter(c for c, _ in ho_pool)),
           "pool_matches_to_training": pool_hits, "pool_matches_to_known_lenses": pool_known,
           "n_heldout_hosts_used_so_far": len(used), "n_heldout_records_so_far": sum(len(v) for v in used.values()),
           "used_matches_to_training": used_hits, "used_matches_to_known_lenses": used_known,
           "known_list_status": kstatus,
           "nearest_pool_to_training_as": round(float(dT.min()), 2),
           "prior_field_cells": dict(Counter(r["cell"] for r in field)),
           "note": "prior_field (the frozen prior's standardiser and reference field-score distribution, B1) includes "
                   "the held-out cells' hosts as unlabelled field objects; no held-out label or lens truth enters it"}
    print(json.dumps({k: v for k, v in out.items() if k not in ("prior_field_cells",)}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
