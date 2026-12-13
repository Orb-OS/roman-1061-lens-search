"""Known-lens controls that ride through the field pipelines but are never field flags.

Instructed by Ops (12 Dec 2026): a control (for example the L013749 review stub, whose search json sets passes_v1 only
so that rescoring picks it up) must never enter the field ranking, the top-20, the de-duplication counts, or any recall
or false-positive tally as a field flag. Every field consumer calls split_controls() or drop_controls() on its records
before ranking or counting, and keeps the controls in a separate, labelled section.
"""

KNOWN_LENS_CONTROLS = {
    ("054m53x61y64", 2): "L013749",
}

ROLE = "known-lens-control"


def _key(rec):
    cell = rec.get("cell")
    label = rec.get("label")
    if (cell is None or label is None) and rec.get("key"):
        cell, _, label = str(rec["key"]).rpartition("_")
    try:
        return (str(cell), int(label))
    except (TypeError, ValueError):
        return (str(cell), label)


def is_control(rec):
    """True if the record is a known-lens control, by cell and label or by an explicit role tag."""
    return rec.get("role") == ROLE or _key(rec) in KNOWN_LENS_CONTROLS


def tag(rec):
    """Return the record with role and lens name set if it is a control; otherwise unchanged."""
    if is_control(rec):
        rec = dict(rec)
        rec["role"] = ROLE
        rec["control_of"] = KNOWN_LENS_CONTROLS.get(_key(rec), rec.get("control_of"))
    return rec


def split_controls(records):
    """(field, controls): controls tagged, field records untouched, input order kept."""
    field, controls = [], []
    for r in records:
        (controls if is_control(r) else field).append(tag(r) if is_control(r) else r)
    return field, controls


def drop_controls(records):
    return split_controls(records)[0]


# --- Catalogued known lenses (Ops, 12 Dec 2026) -------------------------------------------------------------------
# Every field flag is cross-matched against the known-lens list within MATCH_RADIUS_AS. A match is tagged
# "known lens (catalogued)", kept out of new-candidate lists, and reported as a recovered known lens (a recall result).
import json as _json
import math as _math
from pathlib import Path as _Path

MATCH_RADIUS_AS = 3.0
KNOWN_ROLE = "known lens (catalogued)"
KNOWN_FILE = _Path(__file__).resolve().parent / "inventory" / "known-lenses.json"


def load_known(path=KNOWN_FILE):
    """Rows {id, ra, dec, type, source} from known-lenses.json, plus the per-source status (ok / UNVERIFIED)."""
    j = _json.loads(_Path(path).read_text())
    rows, status = [], {}
    for src in ("eclipse", "simbad", "vizier"):
        part = j.get(src) or {}
        if part.get("error") or "rows" not in part:
            status[src] = "UNVERIFIED (unreachable: %s)" % part.get("error", "missing")
            continue
        status[src] = "ok: %d rows; %s%s" % (len(part["rows"]), part.get("source", ""),
                                           ("; sha256 " + part["sha256"]) if part.get("sha256") else "")
        for r in part["rows"]:
            rows.append({"id": r.get("id") or r.get("catalogue"), "ra": float(r["ra"]), "dec": float(r["dec"]),
                         "type": r.get("type", ""), "source": src})
    return rows, status


def _sep_as(ra1, de1, ra2, de2):
    r1, d1, r2, d2 = map(_math.radians, (ra1, de1, ra2, de2))
    s = _math.sin((d2 - d1) / 2) ** 2 + _math.cos(d1) * _math.cos(d2) * _math.sin((r2 - r1) / 2) ** 2
    return _math.degrees(2 * _math.asin(min(1.0, _math.sqrt(s)))) * 3600.0


def known_match(rec, known, radius_as=MATCH_RADIUS_AS):
    """Nearest known lens within radius_as of the record's ra/dec: (row, sep_as), or (None, None)."""
    if rec.get("ra") is None or rec.get("dec") is None:
        return None, None
    best = (None, None)
    for k in known:
        s = _sep_as(float(rec["ra"]), float(rec["dec"]), k["ra"], k["dec"])
        if s <= radius_as and (best[1] is None or s < best[1]):
            best = (k, s)
    return best


def split_field(records, known=None, radius_as=MATCH_RADIUS_AS):
    """(new_candidates, known_recovered, controls, no_position). Controls first, then catalogue matches.
    Records without ra/dec cannot be cross-matched and are returned apart, never as new candidates."""
    if known is None:
        known = load_known()[0]
    field, controls = split_controls(records)
    new, recovered, nopos = [], [], []
    for r in field:
        if r.get("ra") is None or r.get("dec") is None:
            nopos.append(r)
            continue
        k, s = known_match(r, known, radius_as)
        if k is None:
            new.append(r)
        else:
            r = dict(r)
            r.update(role=KNOWN_ROLE, known_id=k["id"], known_type=k["type"], known_source=k["source"],
                     known_sep_as=round(s, 3), match_radius_as=radius_as)
            recovered.append(r)
    return new, recovered, controls, nopos
