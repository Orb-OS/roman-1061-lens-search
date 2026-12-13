"""Coverage assertion for v2.2 ranked outputs (process fix after the r2 input omission, review F1, 13 Dec 2026).

For every inventory cell that has v1 flags in its canonical v1 search record, check that the cell, and each of its
v1 flags, appears in the given ranked output(s), or that the cell is named in an explicit exclusions file with a
reason. Exit 0 only if every flag-bearing cell and every v1 flag is accounted for; exit 1 otherwise; exit 2 on bad
input. Reads JSON only: no pixels, no network, no writes except the optional --report file.

Canonical v1 search record per cell (the rule of the edge-coverage review, r5_r2cells.py, made deterministic):
  1. a scratch search JSON <scratch>/<dir>/search-<cell>.json or <scratch>/<dir>/<sub>/search-<cell>.json that has
     "hosts" and no "stub" in its summary ("venv" paths skipped). Among several, the first in PREF order wins;
     directories not in PREF come after, in sorted path order.
  2. else the first Apple M2 Max Mac batch JSON given with --batch that holds the cell ({"cells": {cell: {summary, hosts}}}).
A v1 flag is a host with passes_v1 true: the rule ranked_v22.py uses to feed the scorer (rescore.flagged and
flags_from_batch). The count with passes_v1 and status "ok" is reported beside it.

Ranked outputs: JSONL score/merged records, or a ranked_v22 report JSON (rows of groups, recovered_known_lenses,
known_lens_controls and no_position). The record id is read from "cand_id" or "key".

  python -I coverage_assert.py --scratch DIR --batch FILE [FILE ...] --ranked FILE [FILE ...]
                               [--inventory FILE] [--expect-cells N] [--expect-flag-cells N] [--expect-flags N]
                               [--exclusions FILE] [--report OUT.json] [--list]

Exclusions file: JSON object {"<cell>": "<non-empty reason>", ...}.

Hardening (13 Dec 2026, r2-supplement reviews: Claude S9, Codex S6). What it establishes is canonical v1 flag-ID
coverage: every canonical v1 flag id has a ranked record. It does not establish that a record carries a score.
  - Inventory guard: exit 2 unless the inventory yields exactly --expect-cells cells (default 118, programme 1061).
  - Malformed input: exit 2 if a canonical source's "hosts" is not a list, or a host lacks an integer label.
  - Denominators: with --expect-flag-cells / --expect-flags, FAIL unless the canonical counts match exactly.
  - Duplicates: FAIL if any ranked id appears more than once across the --ranked files.
  - Unexpected ids: FAIL if a ranked id is not a canonical v1 flag (was info only).
  - Position: FAIL if a ranked record with ra/dec lies more than POS_TOL_AS from its canonical host (records without
    ra/dec, e.g. report-JSON rows, are counted and reported, not checked).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

POS_TOL_AS = 0.1
DEC0 = math.radians(-52.8)

HERE = Path(__file__).resolve().parent
INV_DEFAULT = HERE.parent / "inventory" / "1061-skycell-products.json"
PREF = ["search_v1", "search_b4", "search_63y61", "mac1_cutouts", "mac2_cutouts", "mac3_cutouts", "search_mac1_refused",
        "search_mac2_refused", "search_mac3_refused", "c_verify_443", "mac3_work", "search"]
CELL_RE = re.compile(r"054m53x\d\dy\d\d")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def inventory_cells(path):
    inv = json.loads(Path(path).read_text())
    return sorted({re.search(r"_(054m53x\d\dy\d\d)_", p["filename"]).group(1) for p in inv})


def canonical_scratch(scratch):
    """{cell: (path, doc)} for the canonical scratch search JSON of each cell."""
    scratch = Path(scratch)
    found = {}
    paths = glob.glob(str(scratch / "*" / "search-054m53*.json")) + glob.glob(str(scratch / "*" / "*" / "search-054m53*.json"))
    for f in sorted(paths):
        rel = Path(f).relative_to(scratch).parts
        if "venv" in rel:
            continue
        try:
            d = json.loads(Path(f).read_text())
        except (OSError, ValueError):
            continue
        if "hosts" not in d or "stub" in (d.get("summary") or {}):
            continue
        cell = CELL_RE.search(os.path.basename(f)).group()
        r = PREF.index(rel[0]) if rel[0] in PREF else len(PREF)
        if cell not in found or r < found[cell][0]:
            found[cell] = (r, f, d)
    return {c: (f, d) for c, (_, f, d) in found.items()}


def check_hosts(cell, hosts, src):
    if not isinstance(hosts, list):
        raise ValueError("malformed hosts (not a list) for %s in %s" % (cell, src))
    for h in hosts:
        if not isinstance(h, dict) or isinstance(h.get("label"), bool) or not isinstance(h.get("label"), (int, float)) \
                or int(h["label"]) != h["label"]:
            raise ValueError("malformed host (no integer label) for %s in %s" % (cell, src))
    return hosts


def flags_of(cell, hosts):
    pv = ["%s_%d" % (cell, int(h["label"])) for h in hosts if h.get("passes_v1")]
    ok = sum(1 for h in hosts if h.get("passes_v1") and h.get("status") == "ok")
    pos = {"%s_%d" % (cell, int(h["label"])): (h.get("ra"), h.get("dec")) for h in hosts if h.get("passes_v1")}
    return pv, ok, pos


def ranked_records(path):
    """[(id, ra, dec)] from a ranked JSONL or ranked_v22 report JSON; ra/dec None where the row has none."""
    p = Path(path)
    txt = p.read_text()
    rows = []
    if p.suffix == ".jsonl":
        for line in txt.splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        d = json.loads(txt)
        if not isinstance(d.get("groups"), dict):
            raise ValueError("not a ranked_v22 report JSON (no groups): %s" % path)
        for g in d["groups"].values():
            rows += g.get("rows", [])
        for sec in ("recovered_known_lenses", "known_lens_controls", "no_position"):
            rows += (d.get(sec) or {}).get("rows", [])
    out = [((r.get("cand_id") or r.get("key")), r.get("ra"), r.get("dec")) for r in rows]
    if any(i is None for i, _, _ in out):
        raise ValueError("record without cand_id/key in %s" % path)
    return out


def sep_as(a, b):
    return math.hypot((a[0] - b[0]) * math.cos(DEC0), a[1] - b[1]) * 3600.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inventory", default=str(INV_DEFAULT))
    ap.add_argument("--expect-cells", type=int, default=118, help="inventory cells required (default 118)")
    ap.add_argument("--expect-flag-cells", type=int, help="flag-bearing cells required in the canonical record")
    ap.add_argument("--expect-flags", type=int, help="canonical v1 flags required")
    ap.add_argument("--scratch", required=True, help="root holding the scratch search directories")
    ap.add_argument("--batch", nargs="*", default=[], help="Apple M2 Max Mac batch JSONs, for cells with no scratch search JSON")
    ap.add_argument("--ranked", nargs="+", required=True, help="ranked output(s): .jsonl records or ranked .json")
    ap.add_argument("--exclusions", help="JSON {cell: reason}")
    ap.add_argument("--report", help="write the full result as JSON here")
    ap.add_argument("--list", action="store_true", help="print the canonical source of every inventory cell")
    a = ap.parse_args()

    try:
        cells = inventory_cells(a.inventory)
        if len(cells) != a.expect_cells:
            raise ValueError("inventory yields %d cells, expected %d (empty or incomplete inventory)" % (
                len(cells), a.expect_cells))
        excl = json.loads(Path(a.exclusions).read_text()) if a.exclusions else {}
        bad = [c for c, why in excl.items() if not (isinstance(why, str) and why.strip())]
        if bad:
            raise ValueError("exclusions without a reason: %s" % bad)
        scr = canonical_scratch(a.scratch)
        batches = [(b, json.loads(Path(b).read_text())["cells"]) for b in a.batch]
        recs = []
        for f in a.ranked:
            recs += ranked_records(f)
        src_hosts = {}
        for c in cells:
            if c in scr:
                src_hosts[c] = (scr[c][0], check_hosts(c, scr[c][1]["hosts"], scr[c][0]), "scratch")
            else:
                hit = next(((b, cs[c]) for b, cs in batches if c in cs), None)
                if hit is not None:
                    if "hosts" not in hit[1]:
                        raise ValueError("malformed batch cell (no hosts) for %s in %s" % (c, hit[0]))
                    src_hosts[c] = (hit[0], check_hosts(c, hit[1]["hosts"], hit[0]), "mac_batch")
    except (OSError, ValueError, KeyError) as e:
        print("INPUT ERROR:", e)
        return 2
    ids = [i for i, _, _ in recs]
    present = set(ids)
    present_cells = {i.rsplit("_", 1)[0] for i in ids}
    seen, dups = set(), set()
    for i in ids:
        if i in seen:
            dups.add(i)
        seen.add(i)

    rows, all_flags, canon_pos = [], set(), {}
    for c in cells:
        if c not in src_hosts:
            rows.append({"cell": c, "source_kind": "none", "source": None, "n_flags": None, "n_ok": None,
                         "flags_present": 0, "cell_present": c in present_cells, "excluded": excl.get(c),
                         "missing_flags": []})
            continue
        src, hosts, kind = src_hosts[c]
        fl, ok, pos = flags_of(c, hosts)
        canon_pos.update(pos)
        all_flags.update(fl)
        miss = [k for k in fl if k not in present]
        rows.append({"cell": c, "source_kind": kind, "source": str(src), "source_sha256": sha(src), "n_flags": len(fl),
                     "n_ok": ok, "flags_present": len(fl) - len(miss), "cell_present": c in present_cells,
                     "excluded": excl.get(c), "missing_flags": miss})

    flagged = [r for r in rows if r["n_flags"]]
    nosrc = [r for r in rows if r["source_kind"] == "none"]
    cells_ok = [r for r in flagged if r["cell_present"]]
    n_fl = sum(r["n_flags"] for r in flagged)
    n_fp = sum(r["flags_present"] for r in flagged)
    fail_cells = [r for r in flagged if not r["cell_present"] and not r["excluded"]]
    fail_flags = [r for r in flagged if r["missing_flags"] and not r["excluded"]]
    fail_nosrc = [r for r in nosrc if not r["excluded"]]
    extra = sorted(present - all_flags)
    pos_bad, pos_unchecked = [], 0
    for i, ra, dec in recs:
        cp = canon_pos.get(i)
        if cp is None:
            continue
        if ra is None or dec is None or cp[0] is None or cp[1] is None:
            pos_unchecked += 1
            continue
        s = sep_as((ra, dec), cp)
        if s > POS_TOL_AS:
            pos_bad.append((i, round(s, 3)))
    denom_bad = []
    if a.expect_flag_cells is not None and len(flagged) != a.expect_flag_cells:
        denom_bad.append("flag-bearing cells %d, expected %d" % (len(flagged), a.expect_flag_cells))
    if a.expect_flags is not None and n_fl != a.expect_flags:
        denom_bad.append("canonical v1 flags %d, expected %d" % (n_fl, a.expect_flags))

    print("coverage_assert (canonical v1 flag-ID coverage) | ranked:", ", ".join(a.ranked))
    print("inventory cells %d | canonical v1 record: scratch JSON %d, Apple M2 Max Mac batch JSON %d, none %d" % (
        len(cells), sum(r["source_kind"] == "scratch" for r in rows), sum(r["source_kind"] == "mac_batch" for r in rows),
        len(nosrc)))
    print("cells with 0 v1 flags: %d" % sum(1 for r in rows if r["n_flags"] == 0))
    print("cells with v1 flags present: %d/%d" % (len(cells_ok), len(flagged)))
    print("Canonical v1 flag-ID coverage: %d/%d (passes_v1; with status ok: %d)" % (
        n_fp, n_fl, sum(r["n_ok"] for r in flagged)))
    print("ranked records %d, distinct ids %d, duplicates %d, unexpected ids %d" % (
        len(ids), len(present), len(dups), len(extra)))
    print("position check (<= %.1f\" from canonical host): %d mismatched, %d without ra/dec (not checked)" % (
        POS_TOL_AS, len(pos_bad), pos_unchecked))
    for r in rows:
        if r["source_kind"] == "mac_batch":
            print("  Apple M2 Max Mac-batch-only cell %s: %d v1 flags, %d present (%s)" % (r["cell"], r["n_flags"], r["flags_present"],
                                                                       Path(r["source"]).parent.parent.name))
    for r in flagged:
        if r["excluded"]:
            print("  EXCLUDED %s (%d flags): %s" % (r["cell"], r["n_flags"], r["excluded"]))
    if a.list:
        for r in rows:
            print("  %s %-9s flags %s present %s %s" % (r["cell"], r["source_kind"], r["n_flags"], r["flags_present"],
                                                       r["source"]))
    if a.report:
        Path(a.report).write_text(json.dumps({"inventory": a.inventory, "ranked": a.ranked, "exclusions": excl,
                                              "rows": rows, "extra_records": extra, "duplicate_ids": sorted(dups),
                                              "position_mismatch": pos_bad, "position_unchecked": pos_unchecked,
                                              "denominator_mismatch": denom_bad}, indent=1))
    if fail_cells or fail_flags or fail_nosrc or dups or extra or pos_bad or denom_bad:
        print("FAIL")
        if denom_bad:
            print("  denominators: " + "; ".join(denom_bad))
        if dups:
            print("  duplicate ranked ids (%d): %s" % (len(dups), sorted(dups)[:20]))
        if extra:
            print("  ranked ids not a canonical v1 flag (%d): %s" % (len(extra), extra[:20]))
        if pos_bad:
            print("  position mismatches (%d): %s" % (len(pos_bad), pos_bad[:20]))
        if fail_cells:
            print("  cells with v1 flags and no ranked record (%d, %d flags): %s" % (
                len(fail_cells), sum(r["n_flags"] for r in fail_cells),
                " ".join("%s(%d)" % (r["cell"], r["n_flags"]) for r in fail_cells)))
        part = [r for r in fail_flags if r["cell_present"]]
        if part:
            print("  cells present but missing v1 flags: %s" % " ".join(
                "%s(%d of %d missing)" % (r["cell"], len(r["missing_flags"]), r["n_flags"]) for r in part))
        if fail_nosrc:
            print("  inventory cells with no v1 search record: %s" % " ".join(r["cell"] for r in fail_nosrc))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
