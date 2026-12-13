"""v2.2 D7 multi-start ensemble for a max-use return (instructed by Ops via the lead, 12 Dec 2026). NOT A DETECTION CLAIM.

The max-use job recorded single-start v2 only (v2core.process), which Ops rules is never a feature. This recomputes
v2core.cascade (stage 1 plus the 5-jitter ensemble when gated) for every v2-scored host in the return, from the
returned 279 px dataset NPZs and the per-cell PSF NPZs, read through mac/maxuse_v2.NpzContext. The output is in
ranked_v22 record format with source "maxuse-<sel>" and psf_kind "maxuse-empirical".

  python score_maxuse_v22.py extract --ret DIR --dest DIR
      Extracts only the host NPZs of v2 rows and their cells' PSF NPZs. Regular files only, names must match
      dataset/<cell>/<cell>_(<label>|psf).npz, and no paths outside --dest.
  python score_maxuse_v22.py score --ret DIR --dest DIR --sel NAME --out FILE.jsonl [--shard I --nshard N]
"""
import argparse
import gzip
import hashlib
import json
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mac"))
import maxuse_v2 as MV   # noqa: E402
import v2core as V       # noqa: E402
sys.path.insert(0, str(HERE.parent))
import recid             # noqa: E402  "key" is written as "cand_id" (secret-scan false positive, Ops 12 Dec)

LABEL = ("v2.2 RANKED LIST - NOT A DETECTION CLAIM (v2.2 is an ensemble feature only after D8; detection claims "
         "come from calibrated v3 on held-out data)")
NAME_RE = re.compile(r"^dataset/(054m53x\d\dy\d\d)/(054m53x\d\dy\d\d)_(\d+|psf)\.npz$")


def jdump(o):
    return json.dumps(recid.to_disk(o), default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


def v2_rows(ret, select="all", top=40):
    """select 'all', or 'top-v1': the top `top` hosts by the job's own single-start score plus every v1_flag host
    (Ops via the lead, 12 Dec: (c) limit to the hosts that matter)."""
    rows = [r for r in (json.loads(l) for l in gzip.open(Path(ret) / "scores.jsonl.gz", "rt")) if r["type"] == "v2"]
    if select == "all":
        return rows
    sc = lambda r: (r.get("res") or {}).get("score")
    keep = {r["key"] for r in sorted([r for r in rows if sc(r) is not None], key=lambda r: -sc(r))[:top]}
    keep |= {r["key"] for r in rows if "v1_flag" in (r.get("tiers") or [])}
    return [r for r in rows if r["key"] in keep]


def extract(a):
    rows = v2_rows(a.ret, a.select)
    want = {"dataset/%s/%s_%d.npz" % (r["cell"], r["cell"], r["label"]) for r in rows}
    want |= {"dataset/%s/%s_psf.npz" % (r["cell"], r["cell"]) for r in rows}
    dest = Path(a.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    got = 0
    with tarfile.open(Path(a.ret) / "dataset.tar") as tf:
        for m in tf:
            if m.name not in want:
                continue
            mm = NAME_RE.match(m.name)
            if not m.isreg() or not mm or mm.group(1) != mm.group(2):
                raise ValueError("refusing tar member %r" % m.name)
            out = (dest / m.name).resolve()
            if dest not in out.parents:
                raise ValueError("path escapes dest: %r" % m.name)
            out.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(out, "xb") as fh:
                fh.write(src.read())
            got += 1
    print("extracted", got, "of", len(want), "wanted members ->", dest)
    if got != len(want):
        print("MISSING:", len(want) - got)


def score(a):
    rows = v2_rows(a.ret, a.select)
    rows = [r for i, r in enumerate(sorted(rows, key=lambda r: r["key"])) if i % a.nshard == a.shard]
    dest = Path(a.dest)
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {recid.from_disk(json.loads(l))["key"] for l in out.read_text().splitlines() if l.strip()}
    v2sha = hashlib.sha256(Path(V.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    fh = open(out, "a")
    t00 = time.time()
    for n, r in enumerate(rows):
        if r["key"] in done:
            continue
        hn = dest / "dataset" / r["cell"] / ("%s_%d.npz" % (r["cell"], r["label"]))
        pn = dest / "dataset" / r["cell"] / ("%s_psf.npz" % r["cell"])
        t0 = time.time()
        ctx = MV.NpzContext(str(hn), str(pn))
        kinds = sorted({v.get("kind") for v in ctx.psf_info.values()})
        c = V.cascade(ctx, ctx.x, ctx.y)
        m = ctx.meta
        rec = {"cell": r["cell"], "label": r["label"], "key": r["key"], "ra": m.get("ra"), "dec": m.get("dec"),
               "x": ctx.x, "y": ctx.y, "mag_f146": m.get("mag_f146", m.get("mag")), "tiers": r.get("tiers"),
               "origin": "maxuse-%s" % a.sel, "label_note": LABEL, "source": "maxuse-%s" % a.sel,
               "psf_kind": "maxuse-empirical" if kinds == ["empirical"] else "maxuse-empirical (PSF kinds %s)" % kinds,
               "npz": str(hn), "v2core_sha256_lf": v2sha, "v2_version": V.VERSION,
               "job_single_start": {"score": (r.get("res") or {}).get("score"),
                                    "theta_e": (r.get("res") or {}).get("theta_e")},
               "cascade": c, "seconds": time.time() - t0}
        fh.write(jdump(rec) + "\n")
        fh.flush()
        e = c["ensemble"] or {}
        print("%d/%d %s s1=%s job=%s gated=%s ens=%s te=%s (%.0f s; %.0f s total)" % (
            n + 1, len(rows), r["key"], c["stage1"].get("score"), rec["job_single_start"]["score"], c["gated"],
            e.get("score"), e.get("theta_e"), rec["seconds"], time.time() - t00), flush=True)
    fh.close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("extract")
    x.add_argument("--ret", required=True)
    x.add_argument("--dest", required=True)
    x.add_argument("--select", choices=["all", "top-v1"], default="all")
    s = sub.add_parser("score")
    s.add_argument("--ret", required=True)
    s.add_argument("--dest", required=True)
    s.add_argument("--sel", required=True)
    s.add_argument("--select", choices=["all", "top-v1"], default="all")
    s.add_argument("--out", required=True)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else score(a)


if __name__ == "__main__":
    main()
