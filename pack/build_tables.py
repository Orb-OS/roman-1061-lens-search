"""Build the Monday pack's candidate tables (instructed by Ops; revised 13 Dec 2026 after pack review round 1).

A view only: it never re-ranks anything. Run with python -I from any directory:

    python -I build_tables.py EXPERIMENT_DIR

Every input is named in pack/INPUTS.json with its full sha256; the run stops on any mismatch. It also stops if a class's
ranks are not 1..n in order, if any cand_id repeats, if a top-20 row has no source record, or if the record, object or
score counts differ from the reviewed merged view. Output: pack/TABLES.md and pack/COUNTS.json.

Round-1 review findings handled here: 4 (empirical #1 diagnostic), 6 (statistic named; ensemble tangential), 7 (counts),
9 (fallback rank of 61y64_109), 12 (fallback #4 wording), 13 (jitter ranges; counter-image labels), 15 (full hashes,
unique IDs, ranks, coverage), 17 ("<0.001").
"""
import hashlib, json, sys
from pathlib import Path

TRAIN = {"054m53x60y62", "054m53x63y64"}                                  # v2's training cells
HELD = {"054m53x63y58", "054m53x62y57", "054m53x61y61", "054m53x61y59"}  # v2's held-out cells
NPZ_ROUTE = "NPZ + cached PSF"
T = 5000.0                                                               # v2.2 D8 threshold


def sha(p):
    # hash with LF line endings, as git stores the blob, so a Windows (CRLF) checkout checks the same value
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_inputs(root):
    man = json.loads((root / "pack" / "INPUTS.json").read_text(encoding="utf-8"))
    paths = {}
    for name, ent in man.items():
        if name.startswith("_"):
            continue
        p = root / ent["path"]
        got = sha(p)
        if got != ent["sha256"]:
            raise SystemExit("input %s (%s): sha256 %s, expected %s" % (name, ent["path"], got, ent["sha256"]))
        paths[name] = p
    return paths


def jsonl(p):
    out = {}
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            cid = rec.get("cand_id")
            if cid in out:
                raise SystemExit("duplicate cand_id %s in %s" % (cid, p.name))
            out[cid] = rec
    return out


def f3(x):
    return "n/a" if x is None else ("<0.001" if x < 0.001 else "%.3f" % x)


def rng(v, fmt):
    v = [x for x in v if x is not None]
    return (fmt % min(v)) + " to " + (fmt % max(v)) if v else "n/a"


def counter_label(rec, gated):
    c = rec["cascade"]
    if gated:
        e = c["ensemble"]
        return "%s (LLR %.0f)" % (e.get("counter"), e.get("counter_llr") or 0)
    ch = (c["stage1"].get("checks") or {}).get("counter") or {}
    return "%s (LLR %.0f)" % (ch.get("result"), ch.get("llr") or 0)


def main(root):
    root = Path(root)
    P = load_inputs(root)
    mv = json.loads(P["merged_view"].read_bytes())
    src = jsonl(P["r2_records"])
    sup = jsonl(P["supplement_records"])
    overlap = set(src) & set(sup)
    if overlap:
        raise SystemExit("cand_id in both r2 and the supplement: %s" % sorted(overlap)[:5])
    src.update(sup)
    cnn = {}
    for r in json.loads(P["cnn_crosscheck"].read_bytes())["rows"]:
        if r["cand_id"] in cnn:
            raise SystemExit("duplicate cand_id %s in the CNN cross-check" % r["cand_id"])
        cnn[r["cand_id"]] = r
    v3 = {}
    for cid, rec in jsonl(P["v3_field_run"]).items():
        out = rec.get("v3_out")
        v3[cid] = None if not out else (out["score"], out["pass"])

    # ---- validation and counts (finding 7 and 15) ----
    if len(src) != mv["n_records"]:
        raise SystemExit("records %d, merged view says %d" % (len(src), mv["n_records"]))
    numeric = {cid for cid, r in src.items()
               if isinstance((r.get("cascade") or {}).get("stage1", {}).get("score"), (int, float))}
    seen = set()
    for cls in ("empirical", "fallback", "not_scored"):
        rows = mv["classes"][cls]["rows"]
        if [r["merged_rank"] for r in rows] != list(range(1, len(rows) + 1)):
            raise SystemExit("%s ranks are not 1..n" % cls)
        for r in rows:
            if r["cand_id"] in seen or r["cand_id"] not in src:
                raise SystemExit("row %s repeated or without a source record" % r["cand_id"])
            seen.add(r["cand_id"])
    ns = {r["cand_id"] for r in mv["classes"]["not_scored"]["rows"]}
    ns_scored_elsewhere = set()
    for p in mv["pairs"]:
        for a, b in (("a", "b"), ("b", "a")):
            if p[a] in ns and p[b + "_class"] != "not_scored":
                ns_scored_elsewhere.add(p[a])
    n_rows = {c: len(mv["classes"][c]["rows"]) for c in ("empirical", "fallback", "not_scored")}
    emp_v2 = sum(r["cand_id"] in numeric for r in mv["classes"]["empirical"]["rows"])
    counts = dict(records=len(src), records_with_numerical_score=len(numeric), unique_objects=mv["n_unique_objects_all"],
                  objects_with_numerical_score=mv["n_unique_objects_all"] - len(ns - ns_scored_elsewhere),
                  rows=n_rows, recovered=mv["recovered_known_lenses"]["n"], empirical_rows_with_v2_score=emp_v2,
                  cross_class_objects=len(mv["cross_class_objects"]), same_object_pairs=len(mv["pairs"]))
    # threshold exceedance at T = 5000 (review round 2, finding 19): ranking statistic, gated, and the full detection
    # geometry (gated, ensemble median >= T, multiply imaged, ensemble tangential not FAIL)
    exc = {}
    for cls in ("empirical", "fallback"):
        rows = [r for r in mv["classes"][cls]["rows"] if r["rank_score"] is not None and r["rank_score"] >= T]
        det = 0
        for r in rows:
            e = (src[r["cand_id"]]["cascade"].get("ensemble") or {}) if r["gated"] else {}
            det += bool(e and e.get("score", -1) >= T and e.get("multiply_imaged") and e.get("tangential") != "FAIL")
        exc[cls] = dict(exceed=len(rows), gated=sum(bool(r["gated"]) for r in rows), detection_geometry=det)
    counts["threshold_5000"] = exc
    expected = dict(threshold_5000={"empirical": dict(exceed=4, gated=4, detection_geometry=3),
                                    "fallback": dict(exceed=24, gated=22, detection_geometry=22)},
                    records=651, records_with_numerical_score=641, unique_objects=634, objects_with_numerical_score=632,
                    rows={"empirical": 112, "fallback": 525, "not_scored": 4}, recovered=2, empirical_rows_with_v2_score=107,
                    cross_class_objects=7, same_object_pairs=17)
    for k, v in expected.items():
        if counts[k] != v:
            raise SystemExit("count %s = %s, reviewed value %s" % (k, counts[k], v))
    (root / "pack" / "COUNTS.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")

    fb_rank = {r["cand_id"]: r["merged_rank"] for r in mv["classes"]["fallback"]["rows"]}
    emp_rank = {r["cand_id"]: r["merged_rank"] for r in mv["classes"]["empirical"]["rows"]}
    notes = {
        "054m53x63y58_66": "Already a v3 held-out false-positive diagnostic: it was drawn as a non-lens null host for "
                           "v3's held-out test and passed v3 (score 2.907). On the full coadd its v2.2 median was 8077 "
                           "(9094 here, cached route). θE 0.28\", colour FAIL. Its true nature is unknown.",
        "054m53x61y55_53": "Ensemble tangential test FAIL (the stage-1 test passed, so it is gated).",
        "054m53x61y55_214": "Same object as fallback #%d 054m53x61y54_10." % fb_rank["054m53x61y54_10"],
        "054m53x58y56_21": "Scored the same way by B1 and v2.2 (same cutout, Gaussian PSF), so not independent. B1 score "
                           "1160 against its threshold 7911 (B1 rank 2 of 67). Own-cell PSF refit (predeclared; it also "
                           "changed the noise model and cutout size): median 7281 became 6874, θE 1.193\" became "
                           "1.203\", all five fits 5864 to 7189. v3 diagnostic score 1.668 (below 2.61). Picked for its "
                           "high score.",
        "054m53x63y56_161": "Not gated (tangential FAIL): the statistic is the single-start value; no ensemble median.",
        "054m53x58y55_16": "Same object as 054m53x59y55_110.",
        "054m53x61y54_10": "Same object as empirical #%d 054m53x61y55_214." % emp_rank["054m53x61y55_214"],
    }
    L = ["# Candidate tables (generated by pack/build_tables.py from pack/INPUTS.json; do not edit by hand)", "",
         "Every input is checked against its full sha256 in pack/INPUTS.json.", "",
         "Columns: **statistic** is the v2.2 modified ΔBIC ranking statistic (the five-fit median for gated hosts, "
         "otherwise the single-start value); **range** is the spread over the five jittered fits; **θE** is the Einstein "
         "radius of the fitted lens model, conditional on that model, with its range over the five fits; **counter** is "
         "the counter-image result and its log-likelihood ratio; **seen by CNN** marks hosts that were in a CNN's "
         "training data.", ""]
    for cls, title in (("empirical", "Empirical PSF: top 20"),
                       ("fallback", "PSF fallback: top 20, indicative only, not comparable with the empirical list")):
        L += ["## " + title, "",
              "| # | host | RA, Dec (deg) | route | gated | statistic | range over 5 fits | θE (\") | θE range | counter | colour | tangential | v3 score (pass 2.61) | CNN A p_lens | CNN B p_lens / p_contam | seen by CNN | v2 split | note |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in mv["classes"][cls]["rows"][:20]:
            cid = r["cand_id"]
            rec = src[cid]
            cell = cid.rsplit("_", 1)[0]
            g = bool(r["gated"])
            ens = (rec["cascade"].get("ensemble") or {}) if g else {}
            route = ("fallback PSF" if cls == "fallback" else
                     NPZ_ROUTE if "cached" in (r.get("psf_kind") or "") else "full coadd")
            stat = r["dbic_median"] if g else r["dbic_stage1"]
            v = v3.get(cid)
            vtxt = ("not scored (outside v3 domain)" if cls == "fallback" else
                    "not in v3 run" if cid not in v3 else "not scored" if v is None else
                    "%.2f %s" % (v[0], "PASS" if v[1] else "below"))
            if cid not in cnn:
                raise SystemExit("top-20 row %s has no CNN cross-check row" % cid)
            c = cnn[cid]
            # training membership is by position and independent of scoring coverage (review round 2, finding 1)
            seen_by = ", ".join(n for n, f in (("A and B (pretrain)", c["pretrain_train"] or c["pretrain_val"]),
                                               ("B (hard negative)", c["finetune_hardneg"])) if f) or "no"
            if c["in_cnn_field"]:
                a = f3(c["A_p_lens"])
                b = "%s / %s" % (f3(c["B_p_lens"]), f3(c["B_p_contam"]))
                if c.get("cnn_join") == "position":
                    a += " (as %s)" % c["cnn_id"]
            else:
                a = b = "not in CNN field"
            note = [notes.get(cid, "")]
            if route == NPZ_ROUTE and cid != "054m53x63y58_66":
                note.append("Cached route; equivalence to the full coadd UNVERIFIED.")
            L.append("| %d | %s | %.5f, %.5f | %s | %s | %.0f | %s | %.2f | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["merged_rank"], cid, r["ra"], r["dec"], route, "yes" if g else "no", stat,
                rng(ens.get("scores", []), "%.0f") if g else "single fit", r["theta_e"],
                rng(ens.get("theta_es", []), "%.2f") if g else "single fit",
                counter_label(rec, g), r["colour"], r["tangential"], vtxt, a, b, seen_by,
                "training cell" if cell in TRAIN else "held-out cell" if cell in HELD else "", " ".join(n for n in note if n)))
        L.append("")
    L += ["## Rows outside the top 20 mentioned in the text", ""]
    k = "054m53x61y64_109"
    r = next(x for x in mv["classes"]["fallback"]["rows"] if x["cand_id"] == k)
    L.append("- %s: fallback #%d, statistic %.0f, θE %.2f\". Unstable across machines: single-start statistic 5524 on the "
             "Apple M2 Max Mac and −60 on the Windows laptop (sel5)." % (k, r["merged_rank"], r["rank_score"], r["theta_e"]))
    for k2, (score, ok) in sorted((kk, vv) for kk, vv in v3.items() if vv and vv[1]):
        r = next(x for x in mv["classes"]["empirical"]["rows"] if x["cand_id"] == k2)
        L.append("- %s: the only v3 pass in the field run (score %.2f against 2.61); empirical #%d, %s, statistic %.0f, "
                 "θE %.2f\". It is in cell x60y59, outside the CNN field, so it has no CNN score." % (
                     k2, score, r["merged_rank"], "gated" if r["gated"] else "not gated", r["rank_score"], r["theta_e"]))
    (root / "pack" / "TABLES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote TABLES.md and COUNTS.json", json.dumps(counts))


if __name__ == "__main__":
    main(sys.argv[1])
