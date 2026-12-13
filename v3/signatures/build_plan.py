"""Build the stamp plan: which hosts, in which cells, as positives or nulls (PIXEL_SIGNATURES.md, Data).

Positives: v2's own training injections (60y62, 63y64; truth parameters re-rendered exactly, v2 Delta BIC known)
plus extra prior-drawn injections in the same training cells; real ECLIPSE lenses with local pixels.
Nulls: v2's held-out null hosts (61y59, 61y61, 62y57, 63y58; v2 Delta BIC known) plus extra v1-population hosts
in those and every other local cell (8" ECLIPSE exclusion, stricter than the 5" asked). v2's held-out injections
are kept as a secondary positive set (reported separately; not used for the primary AUC).

  python build_plan.py --v2work DIR --S DIR --out PLAN.json
"""
import argparse
import glob
import json
from pathlib import Path

TRAIN = ["054m53x60y62", "054m53x63y64"]
HELD = ["054m53x61y59", "054m53x61y61", "054m53x62y57", "054m53x63y58"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2work", required=True)
    ap.add_argument("--S", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-nulls", type=int, default=40)
    ap.add_argument("--extra-inj", type=int, default=100)
    a = ap.parse_args()
    S = Path(a.S)
    dirs = [S / "data", S / "data_mac1", S / "data_mac2"]
    cells = {}
    for d in dirs:
        for f in glob.glob(str(d / "*_f146_coadd.asdf")):
            c = Path(f).name.split("_")[3]
            if len(glob.glob(str(d / ("*_%s_*_coadd.asdf" % c)))) == 5 and glob.glob(str(d / ("*_%s_f146_cat.parquet" % c))):
                cells.setdefault(c, str(d))
    plan = {c: {"data": d, "hosts": []} for c, d in sorted(cells.items())}
    for c in TRAIN + HELD:
        f = Path(a.v2work) / ("%s_%s.jsonl" % ("train" if c in TRAIN else "heldout", c))
        for line in f.read_text().splitlines():
            r = json.loads(line)
            h = {"key": r["key"], "type": r["type"], "split": r["split"], "v2_score": r["res"].get("score")}
            if r["type"] == "known":
                h.update(x=r["x"], y=r["y"], id=r["id"], grade=r["grade"])
            else:
                h.update(x=r["host"]["x"], y=r["host"]["y"], label=r["host"]["label"], mag_f146=r["host"]["mag_f146"])
            if r["type"] == "inj":
                h["truth"] = r["truth"]
            plan[c]["hosts"].append(h)
    for line in (Path(a.v2work) / "known_v2.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["key"].startswith("EUCL-DR1-L003345"):
            continue                                   # already in train_63y64 as type known
        if r["cell"] in plan:
            plan[r["cell"]]["hosts"].append({"key": r["key"], "type": "known", "x": r["x"], "y": r["y"], "id": r["id"],
                                             "grade": r["grade"], "v2_score": (r.get("res") or {}).get("score")})
    for c in plan:
        plan[c]["extra_nulls"] = 0 if c in TRAIN else a.extra_nulls
        plan[c]["extra_inj"] = a.extra_inj if c in TRAIN else 0
    Path(a.out).write_text(json.dumps(plan, indent=1))
    for c, s in plan.items():
        print(c, s["data"], len(s["hosts"]), "extra nulls", s["extra_nulls"], "extra inj", s["extra_inj"])


if __name__ == "__main__":
    main()
