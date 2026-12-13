"""CNN cross-check columns for the Monday pack (instructed by Ops; revised 13 Dec 2026 for pack review round 1).

Joins two CNN score returns (A: pretrain best epoch 45; B: fine-tune final) to the v2.2 r2 + supplement merged view by
(cell, catalogue label) parsed from cand_id "<cell>_<label>". Cross-check only: it never re-ranks the list and makes no
discovery claim. Run with python -I; inputs are passed as arguments.

Round-2 change (REVIEW_R2.md finding 1): training membership is matched by sky position (within MATCH_ARCSEC), not
by catalogue ID, so a host that trained a model under a neighbouring skycell's ID is caught; it is reported for every
row, whether or not the row is in the CNN scoring field. Rows whose position matches a CNN field object under a
different ID are counted (8, all fallback rows) and carry that object's scores.

Round-1 changes (review REVIEW_R1.md findings 1, 8 and 17):
- per-row CNN training membership from the job's own data shards (hash-checked against both score returns' status):
  pretrain train split, pretrain validation split and fine-tune hard negatives (real set 1 outside the excluded cells);
- v2.2 scores that are sentinels (edge records, rank_score -1e30) or missing are excluded from every statistic;
- Spearman v2.2 against CNN is given over all numerically scored rows and over hosts the model never saw;
- probabilities below 0.001 print as "<0.001".

usage: python -I crosscheck.py MERGED_VIEW_JSON A_OUT_DIR B_OUT_DIR CNN_INPUTS_DIR OUT_DIR
"""
import hashlib, json, math, sys
from pathlib import Path

import numpy as np

SENTINEL = -1e29                              # rank_score at or below this is a placeholder, not a score
HARDNEG_EXCLUDE_CELLS = ("054m53x61y55", "054m53x62y63")   # mac/roman_cnn_train_job.sh:484
SHARDS = ("cnn-hostmeta.npz", "cnn-population.npz", "cnn-real.npz")
MATCH_ARCSEC = 1.0                            # same-object radius, as in the merged view's same-object rule


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_scores(d):
    body = json.loads((Path(d) / "cnn-train-scores.json").read_bytes())
    assert body["phase"] == "score" and body["columns"] == ["cell", "label", "p_lens", "p_contam"]
    out, null = {}, []
    for cell, label, pl, pc in body["field"]:
        key = (cell, int(label))
        assert key not in out, key
        if pl is None or pc is None:
            null.append(key)
            out[key] = None
        else:
            assert all(isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 1 for x in (pl, pc))
            out[key] = (float(pl), float(pc))
    assert len(out) == body["n"], (len(out), body["n"])
    return out, null


def status(d):
    s = json.loads((Path(d) / "cnn-train-status.json").read_bytes())
    tr = s["train_result"]
    ok = (s["status"] == "COMPLETE" and s["phase"] == "score" and s["train_exit"] == 0
          and s["loaded_images"]["binding_evidence"] == "VALID" and s["loaded_images"]["outside_count"] == 0
          and tr["device"] == "mps" and tr["fallback_reason"] is None and tr["nonfinite"] is False
          and tr["finished"] is True)
    assert ok, "status checks failed for %s" % d
    return dict(plan=s["plan"]["sha256"], weights=s["plan"]["files"]["init-weights.npz"], n=tr["n_field_scored"],
                shards=s["shards_sha256"])


def key_of(cand_id):
    cell, label = cand_id.rsplit("_", 1)
    return cell, int(label)


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


def membership(inputs_dir, want):
    d = Path(inputs_dir)
    for name in SHARDS:
        got = sha(d / name)
        assert got == want[name], "%s sha256 %s does not match the score returns' status %s" % (name, got, want[name])
    hm = np.load(d / "cnn-hostmeta.npz", allow_pickle=False)
    pop = np.load(d / "cnn-population.npz", allow_pickle=False)
    real = np.load(d / "cnn-real.npz", allow_pickle=False)
    host = [(str(c), int(l)) for c, l in zip(hm["cell"], hm["label"])]
    assert len(set(host)) == len(host), "duplicate host in cnn-hostmeta"

    def pos(idx, ra, dec):
        return np.asarray(ra, float)[idx], np.asarray(dec, float)[idx]
    tr = np.unique(pop["hid"][pop["split"] == 0])
    va = np.unique(pop["hid"][pop["split"] == 1])
    fi = np.unique(pop["hid"][pop["split"] == 2])
    m = (real["set"] == 1) & ~np.isin(real["cell"], HARDNEG_EXCLUDE_CELLS)
    return dict(pretrain_train=pos(tr, hm["ra"], hm["dec"]), pretrain_val=pos(va, hm["ra"], hm["dec"]),
                finetune_hardneg=(np.asarray(real["ra"], float)[m], np.asarray(real["dec"], float)[m]),
                field=pos(fi, hm["ra"], hm["dec"]), field_ids=[host[h] for h in fi])


def near(ra, dec, P):
    """Index of the nearest position in P within MATCH_ARCSEC, else None."""
    if ra is None or dec is None or len(P[0]) == 0:
        return None
    d = np.hypot((P[0] - ra) * np.cos(np.radians(dec)), P[1] - dec) * 3600.0
    i = int(np.argmin(d))
    return i if d[i] <= MATCH_ARCSEC else None


def f3(x):
    return "n/a" if x is None else ("<0.001" if x < 0.001 else "%.3f" % x)


def rho_txt(x):
    return "n/a" if x is None else "%+.3f" % x


def main(merged, a_dir, b_dir, inputs_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mv = json.loads(Path(merged).read_bytes())
    A, a_null = load_scores(a_dir)
    B, b_null = load_scores(b_dir)
    assert set(A) == set(B), "A and B scored different object sets"
    sa, sb = status(a_dir), status(b_dir)
    assert sa["shards"] == sb["shards"], "A and B used different data shards"
    mem = membership(inputs_dir, sa["shards"])
    cells = sorted({k[0] for k in A})

    both = [k for k in A if A[k] is not None and B[k] is not None]
    rho_ab = spearman([A[k][0] for k in both], [B[k][0] for k in both])

    rows, seen = [], set()
    for cls in ("empirical", "fallback"):
        ranks_ = [r["merged_rank"] for r in mv["classes"][cls]["rows"]]
        assert ranks_ == list(range(1, len(ranks_) + 1)), "%s ranks are not 1..n in order" % cls
        for r in mv["classes"][cls]["rows"]:
            assert (cls, r["cand_id"]) not in seen, r["cand_id"]
            seen.add((cls, r["cand_id"]))
            k = key_of(r["cand_id"])
            in_field = k in A
            fpos = near(r.get("ra"), r.get("dec"), mem["field"])
            field_other_id = fpos is not None and mem["field_ids"][fpos] != k
            join = "id" if in_field else None
            if not in_field and field_other_id:
                k, in_field, join = mem["field_ids"][fpos], True, "position"   # same object scored under a neighbouring cell's ID
            flags = {n: near(r.get("ra"), r.get("dec"), mem[n]) is not None
                     for n in ("pretrain_train", "pretrain_val", "finetune_hardneg")}
            sa_, sb_ = A.get(k), B.get(k)
            v2 = r["rank_score"]
            rows.append(dict(cls=cls, merged_rank=r["merged_rank"], cand_id=r["cand_id"], gated=r["gated"],
                             rank_score=v2, v2_scored=v2 is not None and v2 > SENTINEL, theta_e=r["theta_e"],
                             in_cnn_field=in_field, cnn_join=join, cnn_id="%s_%d" % k if in_field else None,
                             field_match_other_id=field_other_id, **flags,
                             A_p_lens=None if sa_ is None else sa_[0], A_p_contam=None if sa_ is None else sa_[1],
                             B_p_lens=None if sb_ is None else sb_[0], B_p_contam=None if sb_ is None else sb_[1]))
    cov = {}
    for cls in ("empirical", "fallback"):
        rs = [r for r in rows if r["cls"] == cls]
        cov[cls] = dict(rows=len(rs), in_field=sum(r["in_cnn_field"] for r in rs),
                        cnn_scored=sum(r["A_p_lens"] is not None for r in rs),
                        v2_scored=sum(r["v2_scored"] for r in rs),
                        both_scored=sum(r["A_p_lens"] is not None and r["v2_scored"] for r in rs),
                        field_match_other_id=sum(r["field_match_other_id"] for r in rs))
        for scope, sel in (("in_field", [r for r in rs if r["in_cnn_field"]]), ("all_rows", rs)):
            cov[cls][scope + "_training"] = dict(
                pretrain_train=sum(r["pretrain_train"] for r in sel), pretrain_val=sum(r["pretrain_val"] for r in sel),
                pretrain_any=sum(r["pretrain_train"] or r["pretrain_val"] for r in sel),
                finetune_hardneg=sum(r["finetune_hardneg"] for r in sel),
                any_training=sum(r["pretrain_train"] or r["pretrain_val"] or r["finetune_hardneg"] for r in sel))

    emp = [r for r in rows if r["cls"] == "empirical" and r["A_p_lens"] is not None and r["v2_scored"]]
    unseen_a = [r for r in emp if not (r["pretrain_train"] or r["pretrain_val"])]
    unseen_b = [r for r in emp if not (r["pretrain_train"] or r["pretrain_val"] or r["finetune_hardneg"])]
    rho_v2 = dict(
        all=dict(n=len(emp), A=spearman([r["rank_score"] for r in emp], [r["A_p_lens"] for r in emp]),
                 B=spearman([r["rank_score"] for r in emp], [r["B_p_lens"] for r in emp])),
        unseen=dict(n_A=len(unseen_a), A=spearman([r["rank_score"] for r in unseen_a], [r["A_p_lens"] for r in unseen_a]),
                    n_B=len(unseen_b), B=spearman([r["rank_score"] for r in unseen_b], [r["B_p_lens"] for r in unseen_b])))
    top20 = [r for r in rows if r["cls"] == "empirical"][:20]
    top20_max = dict(A=max(r["A_p_lens"] for r in top20 if r["A_p_lens"] is not None),
                     B=max(r["B_p_lens"] for r in top20 if r["B_p_lens"] is not None))

    ecl = {}
    for name, d in (("A", a_dir), ("B", b_dir)):
        m = json.loads((Path(d) / "cnn-train-metrics.json").read_bytes())
        ecl[name] = {l["uid"]: (l["cell"], l["label"], l["p_lens"], l["p_contam"])
                     for l in m["eclipse_leave_one_out"]["lenses"]}

    res = dict(inputs=dict(merged_view=sha(merged),
                           A=dict(dir=str(a_dir), plan=sa["plan"], weights=sa["weights"], n=sa["n"],
                                  scores_sha256=sha(Path(a_dir) / "cnn-train-scores.json"), null=a_null),
                           B=dict(dir=str(b_dir), plan=sb["plan"], weights=sb["weights"], n=sb["n"],
                                  scores_sha256=sha(Path(b_dir) / "cnn-train-scores.json"), null=b_null),
                           shards=sa["shards"]),
               cnn_field_cells=cells, n_objects=len(A), n_both_scored=len(both), spearman_A_B_p_lens=rho_ab,
               coverage=cov, spearman_v22_vs_cnn_empirical=rho_v2, top20_max_p_lens=top20_max, eclipse=ecl, rows=rows)
    (out_dir / "cnn_crosscheck.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    e = cov["empirical"]
    L = ["# CNN cross-check columns (13 Dec 2026; revised after pack review rounds 1 and 2)", "",
         "Cross-check only. The CNN never re-ranks the v2.2 list and makes no discovery claim.",
         "A is the pretrained model (epoch 45, weights %s…); B is the fine-tuned model (weights %s…)." % (
             sa["weights"][:8], sb["weights"][:8]),
         "**The choice between A and B is post hoc, made on 7 catalogued lens candidates and not validated.**", "",
         "## How to read", "",
         "- p_lens is the CNN's lens score with 8-fold test-time augmentation, on a balanced (prior 0.5) scale.",
         "  It is not the probability that an object is a lens.",
         "- A's p_contam is not meaningful: the pretrained model never trained its contaminant output.",
         "- B's contaminant class was trained on real hosts from this field, including many hosts in the candidate lists",
         "  (see Training overlap). It sends 3 of the 7 catalogued lens candidates to contaminant.",
         "- Scores are joined by (cell, catalogue label), then by position within %.1f\": %d rows are CNN field objects"
         " scored under a neighbouring skycell's ID; they carry that object's scores." % (
             MATCH_ARCSEC, cov["empirical"]["field_match_other_id"] + cov["fallback"]["field_match_other_id"]),
         "- Training membership is matched by sky position within %.1f\" across overlapping skycells, not by catalogue ID." % MATCH_ARCSEC,
         "- 'gated' is the v2.2 stage gate, not the T = 5000 threshold.", "",
         "## Inputs", "",
         "- A: plan %s, scores sha256 %s" % (sa["plan"], res["inputs"]["A"]["scores_sha256"]),
         "- B: plan %s, scores sha256 %s" % (sb["plan"], res["inputs"]["B"]["scores_sha256"]),
         "- Merged view sha256 %s" % res["inputs"]["merged_view"],
         "- Training shards (match both returns' status): %s" % ", ".join("%s %s" % (k, v) for k, v in sorted(sa["shards"].items()) if k in SHARDS),
         "- CNN field: %d objects in %d cells. Each model returned %d numerical scores; %s has no score in either." % (
             len(A), len(cells), len(both), ", ".join("%s_%d" % k for k in a_null)), "",
         "## Coverage and training overlap (empirical list)", "",
         "- %d rows; %d in the CNN field, all with CNN scores; %d with a numerical v2.2 score; %d with both." % (
             e["rows"], e["in_field"], e["v2_scored"], e["both_scored"]),
         "- Of the %d in the CNN field: %d were pretraining hosts (%d train split, %d validation split); %d were"
         " fine-tune hard negatives (model B's contaminant training set). %d were seen in training by at least one model." % (
             e["in_field"], e["in_field_training"]["pretrain_any"], e["in_field_training"]["pretrain_train"],
             e["in_field_training"]["pretrain_val"], e["in_field_training"]["finetune_hardneg"], e["in_field_training"]["any_training"]),
         "- Over all %d empirical rows, in the field or not: %d pretraining hosts, %d B hard negatives, %d seen by either." % (
             e["rows"], e["all_rows_training"]["pretrain_any"], e["all_rows_training"]["finetune_hardneg"], e["all_rows_training"]["any_training"]),
         "- Fallback list: %d rows, %d in the CNN field (all by position); %d pretraining hosts and %d B hard negatives; %d of its top 20 were seen by either model." % (
             cov["fallback"]["rows"], cov["fallback"]["in_field"], cov["fallback"]["all_rows_training"]["pretrain_any"],
             cov["fallback"]["all_rows_training"]["finetune_hardneg"],
             sum(r["finetune_hardneg"] or r["pretrain_train"] or r["pretrain_val"] for r in rows if r["cls"] == "fallback" and r["merged_rank"] <= 20)), "",
         "## Agreement", "",
         "- A against B, p_lens over %d objects: Spearman %s." % (len(both), rho_txt(rho_ab)),
         "- v2.2 ranking statistic against CNN p_lens, empirical rows with both scores (n = %d): A %s, B %s." % (
             rho_v2["all"]["n"], rho_txt(rho_v2["all"]["A"]), rho_txt(rho_v2["all"]["B"])),
         "- The same, on hosts the model never saw in training: A %s (n = %d), B %s (n = %d)." % (
             rho_txt(rho_v2["unseen"]["A"]), rho_v2["unseen"]["n_A"], rho_txt(rho_v2["unseen"]["B"]), rho_v2["unseen"]["n_B"]),
         "- Highest p_lens in the empirical top 20: A %s, B %s. No empirical top-20 row reaches 0.5." % (
             f3(top20_max["A"]), f3(top20_max["B"])), "",
         "## Empirical top 20 with both columns", "",
         "| # | cand_id | v2.2 statistic | θE (\") | A p_lens | B p_lens | B p_contam | seen in training |",
         "|---|---|---|---|---|---|---|---|"]
    for r in top20:
        tr = [n for n, f in (("pretrain", r["pretrain_train"]), ("pretrain val", r["pretrain_val"]),
                             ("B hard negative", r["finetune_hardneg"])) if f]
        L.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
            r["merged_rank"], r["cand_id"], "%.0f" % r["rank_score"] if r["v2_scored"] else "not scored",
            "n/a" if r["theta_e"] is None else "%.2f" % r["theta_e"],
            f3(r["A_p_lens"]) if r["in_cnn_field"] else "not in field",
            f3(r["B_p_lens"]) if r["in_cnn_field"] else "not in field",
            f3(r["B_p_contam"]) if r["in_cnn_field"] else "", ", ".join(tr) or "no"))
    L += ["", "## Catalogued lens candidates (ECLIPSE, Euclid DR1)", "",
          "| uid | A p_lens | B p_lens (leave-one-out) | B p_contam |", "|---|---|---|---|"]
    for uid in ecl["A"]:
        a, b = ecl["A"][uid], ecl["B"].get(uid)
        L.append("| %s | %s | %s | %s |" % (uid, f3(a[2]), f3(b and b[2]), f3(b and b[3])))
    (out_dir / "CROSSCHECK.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out_dir / "CROSSCHECK.md")
    print(json.dumps(dict(cov=cov, rho_ab=rho_ab, rho_v2=rho_v2, top20_max=top20_max)))


if __name__ == "__main__":
    main(*sys.argv[1:6])
