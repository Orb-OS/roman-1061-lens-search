"""B1 cross-check against the reviewed merged view (r2 + supplement), 13 Dec 2026. Diagnostic only; read-only.
usage: python -I b1x4.py ROOT"""
import json, sys
from pathlib import Path
from scipy.stats import spearmanr

B = Path(r"<WORKDIR>\frontier\B1")
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
import recid  # noqa: E402

CELLS = ["054m53x60y62", "054m53x61y61", "054m53x61y65", "054m53x62y57", "054m53x62y63", "054m53x63y57", "054m53x63y64"]
T1_FALSE = ["054m53x61y65_574", "054m53x61y65_1090", "054m53x61y65_4691", "054m53x63y64_3", "054m53x63y64_11", "054m53x63y64_16"]

mv = recid.from_disk_tree(json.loads((root / "v2/results/ranked_v22_r2_supplement_20261213_merged_view.json").read_text()))
rows = {}
for g, G in mv["classes"].items():
    for r in G["rows"]:
        rows[r["key"]] = (g, r["merged_rank"], r.get("dbic_median"), r.get("dbic_stage1"), r.get("theta_e"),
                          r.get("gated"), r.get("from_list"), r.get("psf_kind"))
for x in mv["recovered_known_lenses"]["rows"]:
    rows[x["key"]] = ("recovered", None, x.get("dbic_median"), x.get("dbic_stage1"), x.get("theta_e"), x.get("gated"),
                      None, x.get("psf_kind"))
size = {g: len(G["rows"]) for g, G in mv["classes"].items()}

# A. the 7 B1 cells in the merged view
print("== A. merged-view records in the 7 B1 cells")
inb = {k: v for k, v in rows.items() if k.rsplit("_", 1)[0] in CELLS}
for g in ("empirical", "fallback", "not_scored", "recovered"):
    ks = sorted((k for k, v in inb.items() if v[0] == g), key=lambda k: (inb[k][1] or 0))
    print(g, len(ks), "of", size.get(g, "-"), "| in top 20:", [(k, inb[k][1]) for k in ks if inb[k][1] and inb[k][1] <= 20])
print("per cell:", {c: sum(1 for k in inb if k.startswith(c)) for c in CELLS})

# B1 null hosts (calibration + held-out) that are merged-view records
null = {}
for f in ("cal_nulls.jsonl", "heldout_nulls.jsonl"):
    for l in open(B / f):
        r = json.loads(l)
        for h in r["hosts"]:
            null[h["key"]] = (r["meta"]["split"], h["score"])
both = sorted(k for k in null if k in rows)
print("B1 null hosts %d; of these, merged-view records: %d" % (len(null), len(both)))
for k in both:
    v = rows[k]
    d = v[2] if v[2] is not None else v[3]
    print("  ", k, null[k][0], "B1 %.0f" % null[k][1], v[0], "rank", v[1], "dBIC", None if d is None else round(d),
          "thetaE", None if v[4] is None else round(v[4], 2), "gated", v[5])
print("T1 held-out false flags in merged view:", [(k, rows[k][0], rows[k][1]) for k in T1_FALSE if k in rows])

# B. T3 cohort against the merged ranks
print("== B. T3 cohort vs merged view")
t3 = {}
for l in open(B / "t3_cohort.jsonl"):
    r = json.loads(l)
    for h in r["hosts"]:
        if h["key"] == r["name"]:
            t3[r["name"]] = h["score"]
order = sorted(t3, key=lambda k: -t3[k])
brank = {k: i + 1 for i, k in enumerate(order)}
inl = [k for k in t3 if k in rows]
print("T3 cohort", len(t3), "in merged view", len(inl), {g: sum(rows[k][0] == g for k in inl) for g in ("empirical", "fallback", "not_scored", "recovered")})
print("T3 not in merged view (dropped as same-object duplicates or absent):", [k for k in t3 if k not in rows])
fb = [k for k in inl if rows[k][0] == "fallback"]
xs = [t3[k] for k in fb]
ys = [rows[k][2] if rows[k][2] is not None else rows[k][3] for k in fb]
print("fallback overlap n", len(xs), "spearman", spearmanr(xs, ys))
for k in sorted(inl, key=lambda k: brank[k]):
    v = rows[k]
    d = v[2] if v[2] is not None else v[3]
    if brank[k] <= 10 or (v[1] and v[1] <= 50):
        print("  ", k, v[0], "merged rank", v[1], "of", size.get(v[0], "-"), "dBIC", None if d is None else round(d),
              "thetaE", None if v[4] is None else round(v[4], 2), "B1 %.0f" % t3[k], "B1 rank", brank[k])
