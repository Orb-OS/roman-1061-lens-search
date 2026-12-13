"""Candidate-id field name for result files on disk (Ops, 12 Dec 2026, instructed by Ops).

The repo secret scan (gitleaks generic-api-key) flags a JSON field named "key" whose value
looks random, and the host ids (for example 054m53x59y61_278) pass its entropy test.
New result files therefore store the id as "cand_id".

The code keeps using "key" in memory. to_disk() renames on write and from_disk() maps either
name on read, so files already committed with "key" load unchanged. Those files stay as
they are.
"""

DISK_FIELD = "cand_id"
MEM_FIELD = "key"


def to_disk(obj):
    """Return a copy with every dict field "key" renamed to "cand_id", recursively."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            nk = DISK_FIELD if k == MEM_FIELD else k
            if nk in out:
                raise ValueError("record has both %r and %r" % (MEM_FIELD, DISK_FIELD))
            out[nk] = to_disk(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [to_disk(v) for v in obj]
    return obj


def from_disk(rec):
    """Give a record read from disk an in-memory "key", from "cand_id" or an old "key"."""
    if isinstance(rec, dict) and MEM_FIELD not in rec and DISK_FIELD in rec:
        rec[MEM_FIELD] = rec.pop(DISK_FIELD)
    return rec


def from_disk_tree(obj):
    """from_disk applied to every dict in a nested structure (for whole JSON reports)."""
    if isinstance(obj, dict):
        for v in obj.values():
            from_disk_tree(v)
        return from_disk(obj)
    if isinstance(obj, list):
        for v in obj:
            from_disk_tree(v)
    return obj
