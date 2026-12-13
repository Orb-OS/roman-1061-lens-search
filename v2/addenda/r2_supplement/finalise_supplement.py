"""r2 supplement: per-flag JSONL beside the rank report, built as r2's merged JSONL was (finalise_ranked2.py logic),
written through recid.to_disk ("cand_id"). PREDECLARATION section 3. NOT A DETECTION CLAIM.

  python -I finalise_supplement.py RANK.json OUT.jsonl SHARD.jsonl [SHARD.jsonl ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import recid  # noqa: E402


def main():
    rank = recid.from_disk_tree(json.loads(Path(sys.argv[1]).read_text()))
    grp_of = {}
    for g, d in rank["groups"].items():
        for x in d["rows"]:
            grp_of[x["key"]] = ("new candidate", g, x["psf_kind"], x["rank"])
    for x in rank["recovered_known_lenses"]["rows"]:
        grp_of[x["key"]] = ("recovered known lens %s (sep %.3f\")" % (x["known_id"], x["known_sep_as"]), "recovered",
                            x["psf_kind"], None)
    for x in rank["known_lens_controls"]["rows"]:
        grp_of[x["key"]] = ("known-lens control", "control", x["psf_kind"], None)
    for x in rank["no_position"]["rows"]:
        grp_of[x["key"]] = ("no position", "nopos", x["psf_kind"], None)
    dd = {}
    for f in sys.argv[3:]:
        for line in Path(f).read_text().splitlines():
            if line.strip():
                r = recid.from_disk(json.loads(line))
                dd[r["key"]] = r
    out = []
    for k, r in sorted(dd.items()):
        t, g, pk, rk = grp_of[k]
        out.append(dict(r, field_type=t, psf_group={"empirical": "empirical PSF", "fallback": "PSF-fallback",
                                                     "not_scored": "not scored"}.get(g, g), psf_kind=pk, group_rank=rk))
    Path(sys.argv[2]).write_text("".join(json.dumps(recid.to_disk(r)) + "\n" for r in out))
    print("records", len(out))


if __name__ == "__main__":
    main()
