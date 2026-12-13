"""r2 + supplement (merged view). PREDECLARATION section 4. NOT A DETECTION CLAIM; a view, replacing neither list.

Ranking: ranked_v22.build_ranking, unchanged, on r2's 533 merged records plus the supplement records (cache v2work).
Empirical and fallback stay separate classes. Cross-cell same-object rule (EDGE_COVERAGE / t3_r2_dups.py): on-sky
separation <= 1.0" (tangent plane, Dec -52.8 deg) and |dF146 kron mag| < 0.75 (separation alone if a mag is missing);
objects = connected components over all records. Within a class one record per object is kept, score-blind:
(1) scored (stage-1 score not null, status not edge / npz_incomplete) before unscored; (2) smallest cand_id.
An object in both classes keeps one record in each and is counted once overall.

  python -I merge_view.py R2_MERGED.jsonl SUP.jsonl --cache DIR --json OUT.json --md OUT.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

V2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V2))
sys.path.insert(0, str(V2.parent))
import recid              # noqa: E402
import ranked_v22 as RV   # noqa: E402

LABEL = "r2 + supplement (merged view)"
DEC0 = np.deg2rad(-52.8)
R_AS, DMAG, T_D8 = 1.0, 0.75, 5000.0


def load(p, src):
    out = []
    for line in Path(p).read_text().splitlines():
        if line.strip():
            r = recid.from_disk(json.loads(line))
            r["_src"] = (src, r.pop("psf_group", None), r.pop("group_rank", None))
            r.pop("field_type", None)
            out.append(r)
    return out


def scored(r):
    s1 = (r.get("cascade") or {}).get("stage1") or {}
    st = str(s1.get("status") or "")
    return s1.get("score") is not None and not st.startswith(("edge", "npz_incomplete"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("r2")
    ap.add_argument("sup")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", required=True)
    a = ap.parse_args()
    recs = load(a.r2, "r2") + load(a.sup, "supplement")
    keys = [r["key"] for r in recs]
    assert len(keys) == len(set(keys)), "r2 and supplement share a key"
    src = {r["key"]: r["_src"] for r in recs}
    byk = {r["key"]: r for r in recs}
    out, _ = RV.build_ranking([{k: v for k, v in r.items() if k != "_src"} for r in recs], a.cache)

    pos = [r for r in recs if r.get("ra") is not None and r.get("dec") is not None]
    xy = np.c_[np.array([r["ra"] for r in pos]) * np.cos(DEC0), np.array([r["dec"] for r in pos])] * 3600.0
    pairs = []
    for i, j in sorted(cKDTree(xy).query_pairs(R_AS)):
        ma, mb = pos[i].get("mag_f146"), pos[j].get("mag_f146")
        dm = abs(ma - mb) if ma is not None and mb is not None else None
        if dm is not None and dm >= DMAG:
            continue
        pairs.append((pos[i]["key"], pos[j]["key"], float(np.hypot(*(xy[i] - xy[j]))), dm))
    par = {k: k for k in keys}

    def f(k):
        while par[k] != k:
            par[k] = par[par[k]]
            k = par[k]
        return k
    for p, q, _, _ in pairs:
        par[f(p)] = f(q)
    comp = {k: f(k) for k in keys}

    where = {}
    for g in ("empirical", "fallback", "not_scored"):
        for x in out["groups"][g]["rows"]:
            where[x["key"]] = g
    for sec, name in (("recovered_known_lenses", "recovered"), ("known_lens_controls", "control"), ("no_position", "nopos")):
        for x in out[sec]["rows"]:
            where[x["key"]] = name

    res = {"label": LABEL + " - NOT A DETECTION CLAIM; a view: r2 and the supplement list are unchanged",
           "rule": {"sep_as_max": R_AS, "dmag_max_exclusive": DMAG, "keep": "scored before unscored, then smallest cand_id",
                    "ranking": "ranked_v22.build_ranking (unchanged): D7 median dBIC if gated, else stage-1 dBIC"},
           "n_records": len(recs), "n_r2": sum(1 for r in recs if r["_src"][0] == "r2"),
           "n_supplement": sum(1 for r in recs if r["_src"][0] == "supplement"),
           "n_unique_objects_all": len(set(comp.values())), "classes": {}, "pairs": [],
           "recovered_known_lenses": out["recovered_known_lenses"], "known_lens_controls": out["known_lens_controls"],
           "no_position": out["no_position"], "psf_kind_relabelled": out["psf_kind_relabelled"]}
    dropped = {}
    for g in ("empirical", "fallback", "not_scored"):
        rows = out["groups"][g]["rows"]
        members = {}
        for x in rows:
            members.setdefault(comp[x["key"]], []).append(x["key"])
        keep = {}
        for c, ks in members.items():
            keep[c] = sorted(ks, key=lambda k: (not scored(byk[k]), k))[0]
            for k in ks:
                if k != keep[c]:
                    dropped[k] = (g, keep[c])
        kept = []
        for x in rows:
            if keep[comp[x["key"]]] != x["key"]:
                continue
            s = src[x["key"]]
            x = dict(x, merged_rank=len(kept) + 1, from_list=s[0], source_rank=s[2],
                     ra=byk[x["key"]].get("ra"), dec=byk[x["key"]].get("dec"))
            x.pop("rank", None)
            kept.append(x)
        gated = [x for x in kept if x["gated"]]
        res["classes"][g] = {
            "records": len(rows), "records_r2": sum(src[x["key"]][0] == "r2" for x in rows),
            "records_supplement": sum(src[x["key"]][0] == "supplement" for x in rows),
            "unique_objects": len(kept), "gated": len(gated),
            "gated_median_ge_T5000": sum(1 for x in gated if (x["dbic_median"] or -1e30) >= T_D8),
            "cells": sorted({x["key"].rsplit("_", 1)[0] for x in kept}),
            "top20_new_from_supplement": [x for x in kept[:20] if x["from_list"] == "supplement"],
            "rows": kept}
    for p, q, sep, dm in pairs:
        res["pairs"].append({"a": p, "b": q, "sep_as": round(sep, 3), "dmag": None if dm is None else round(dm, 3),
                             "a_class": where.get(p), "b_class": where.get(q), "a_from": src[p][0], "b_from": src[q][0],
                             "dropped": [k for k in (p, q) if k in dropped]})
    res["n_pairs"] = len(pairs)
    res["n_pairs_involving_supplement"] = sum(1 for x in res["pairs"] if "supplement" in (x["a_from"], x["b_from"]))
    res["cross_class_objects"] = sorted({comp[x["a"]] for x in res["pairs"]
                                         if {x["a_class"], x["b_class"]} == {"empirical", "fallback"}})
    Path(a.json).write_text(json.dumps(recid.to_disk(res), indent=1, default=float))

    def fm(v, p=0):
        return "-" if v is None else "%.*f" % (p, v)

    def route(x):
        # md-only label (review fixes 13 Dec: Claude S2). Scores and the JSON are unchanged.
        k = str(x.get("psf_kind") or "")
        if k.startswith("PSF-fallback"):
            return "fallback PSF"
        return "NPZ + cached PSF" if "(cached)" in k else "full coadd"
    L = ["# " + res["label"], "",
         "Built %s from r2 (%d records) and the 13 Dec supplement (%d records). Classes are never merged. Same-object "
         "rule: sep <= 1.0\" and |dmag| < 0.75; one record kept per object per class (scored first, then smallest "
         "cand_id; score-blind). %d records = %d unique objects overall; %d same-object pairs (%d involve a "
         "supplement record)." % (LABEL, res["n_r2"], res["n_supplement"], len(recs), res["n_unique_objects_all"],
                                  len(pairs), res["n_pairs_involving_supplement"]), "",
         # Review fixes, 13 Dec 2026 (Codex S4, S7; Claude S2): carry the interpretation into the standalone tables.
         "**How to read these tables (not a detection claim).** Ranks order model features within each PSF class. "
         "Both supplement entries with gated median dBIC >= 5000 lie below the approximate 0.9\" confirmability floor. "
         "Empirical #1 has theta_E 0.280\" and fails colour. Empirical #3 has theta_E 0.475\" and untestable colour. "
         "Fallback #5 has theta_E 0.508\" and fails the tangential test, so its stage-1 dBIC of 6875 has no ensemble "
         "median. The gate requires an eligible, unscreened fit, positive score, multiple imaging and a tangential "
         "result other than FAIL; a positive stage-1 dBIC alone does not gate.", "",
         "**Route.** 'NPZ + cached PSF' rows were scored from NPZ cutouts with the cached empirical cell PSF and an "
         "error plane estimated from the cutout; no r2 record used this route, and score equivalence to the "
         "full-coadd route is UNVERIFIED.", "",
         "**Ordering.** Candidate ranks are separate by PSF class and reproduce frozen r2 ordering, including its "
         "bottom placement of the screened zero-score record. The two recovered catalogue matches share a separate "
         "appendix.", ""]
    for g, title in (("empirical", "Empirical cell PSF"), ("fallback", "PSF-fallback: indicative only, not comparable"),
                     ("not_scored", "Not scored")):
        c = res["classes"][g]
        L += ["## %s: %d records (%d r2 + %d supplement) = %d unique objects; gated %d; gated median >= 5000: %d" % (
            title, c["records"], c["records_r2"], c["records_supplement"], c["unique_objects"], c["gated"],
            c["gated_median_ge_T5000"]), "",
            "| merged rank | host | from | source rank | route | gated | median dBIC | stage-1 dBIC | theta_E | counter LLR | colour | tang |",
            "|" + "---|" * 12]
        for x in c["rows"][:20 if g != "not_scored" else 50]:
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                x["merged_rank"], x["key"], x["from_list"], x["source_rank"], route(x), "Y" if x["gated"] else "n",
                fm(x["dbic_median"]), fm(x["dbic_stage1"]), fm(x["theta_e"], 3), fm(x["counter_llr"]), x["colour"],
                x["tangential"]))
        L.append("")
    L += ["## Same-object pairs (%d)" % len(pairs), "", "| A | class | from | B | class | from | sep (\") | dmag | dropped |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in res["pairs"]:
        L.append("| %s | %s | %s | %s | %s | %s | %.3f | %s | %s |" % (
            x["a"], x["a_class"], x["a_from"], x["b"], x["b_class"], x["b_from"], x["sep_as"], fm(x["dmag"], 3),
            ", ".join(x["dropped"]) or "none (different classes)"))
    L += ["", "Recovered known lenses: " + ", ".join("%s = %s" % (x["key"], x.get("known_id")) for x in
                                                   out["recovered_known_lenses"]["rows"]),
          "Known-lens controls: %d. No position: %d." % (out["known_lens_controls"]["n"], out["no_position"]["n"])]
    Path(a.md).write_text("\n".join(L) + "\n", encoding="utf-8")
    for g in ("empirical", "fallback", "not_scored"):
        c = res["classes"][g]
        print(g, {k: c[k] for k in ("records", "records_r2", "records_supplement", "unique_objects", "gated",
                                     "gated_median_ge_T5000")}, "top20 new:", [x["key"] for x in c["top20_new_from_supplement"]])
    print("unique all", res["n_unique_objects_all"], "pairs", len(pairs), "with supplement", res["n_pairs_involving_supplement"])


if __name__ == "__main__":
    main()
