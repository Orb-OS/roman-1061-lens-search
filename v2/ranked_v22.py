"""v2.2 RANKED LIST of field flags (Ops decision (a), D8 interim). NOT A DETECTION CLAIM.

Until D8's frozen T has been applied, v2.2 field output is a ranked list with features (median dBIC, theta_E,
counter-image LLR, checks). No record here is a detection. Every output file carries that label.

Sources: search_v1-format directories (search-<cell>.json, review/<cell>/<cell>_<label>.npz) and Apple M2 Max Mac batch.json
files ({"cells": {cell: {summary, hosts}}}, NPZs under --npz-root/review/<cell>/). A flag is scored from the full
coadds if all five are in one of the --data dirs (cell's empirical PSF), else from its NPZ at the catalogue
sub-pixel centre with the cached cell PSF/noise (v2work/ctx_<cell>) if present, else PSF-fallback.

  python ranked_v22.py score --search DIR [DIR ...] --batch FILE --npz-root DIR --data DIR [DIR ...] --cache DIR
                             --out FILE.jsonl [--cells ...]
  python ranked_v22.py rank FILE.jsonl [FILE.jsonl ...] --md OUT.md --json OUT.json
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import field_controls as FC   # noqa: E402  known-lens controls are never field flags (Ops, 12 Dec)
import recid                  # noqa: E402  "key" is written as "cand_id" (secret-scan false positive, Ops 12 Dec)

import rescore as R
import v2core as V

LABEL = "v2.2 RANKED LIST - NOT A DETECTION CLAIM (v2.2 is an ensemble feature only after D8; detection claims come from calibrated v3 on held-out data)"


def jdump(o):
    return json.dumps(recid.to_disk(o), default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


def flags_from_search(d):
    out = []
    for f in R.flagged(d):
        f["origin"] = str(d)
        f["npz"] = str(Path(d) / "review" / f["cell"] / ("%s_%d.npz" % (f["cell"], f["label"])))
        out.append(f)
    psf = {}
    for f in glob.glob(str(Path(d) / "search-*.json")):
        s = json.loads(Path(f).read_text())["summary"]
        psf[s["cell"]] = s.get("psf")
    return out, psf


def flags_from_batch(path, npz_root):
    j = json.loads(Path(path).read_text())
    out, psf = [], {}
    for cell, c in j["cells"].items():
        psf[cell] = (c.get("summary") or {}).get("psf")
        for h in c.get("hosts", []):
            if h.get("passes_v1"):
                v1 = max((a.get("sn_int", 0) for a in h.get("arcs", [])), default=None)
                out.append({"cell": cell, "label": int(h["label"]), "ra": h["ra"], "dec": h["dec"], "x": h["x"],
                            "y": h["y"], "mag_f146": h.get("mag_f146"), "v1_max_sn_int": v1, "origin": str(path),
                            "npz": str(Path(npz_root) / "review" / cell / ("%s_%d.npz" % (cell, int(h["label"]))))})
    return out, psf


class FallbackNpzContext(R.NpzContext):
    """NpzContext without a cell cache: Gaussian PSF at the search summary's empirical FWHM where recorded."""

    def __init__(self, npz, cell, cache_dir, psf_summary):
        super().__init__(npz, cell, cache_dir)
        if self.source.startswith("npz + cell context cache"):
            self.psf_kind = "cell empirical PSF (cached)"
            return
        if psf_summary:
            for b, v in psf_summary.items():
                if b in self.psf and v and v.get("fwhm_as"):
                    self.psf[b] = V.gauss_psf(float(v["fwhm_as"]))
                    self.psf_info[b] = {"kind": "gaussian", "fwhm_as": float(v["fwhm_as"]), "n": v.get("n")}
            self.psf_kind = "PSF-fallback (Gaussian at the cell's recorded FWHM; noise defaults UNVERIFIED)"
        else:
            self.psf_kind = "PSF-fallback (Gaussian default FWHM; noise defaults UNVERIFIED)"
        self.source = "npz + " + self.psf_kind


def coadd_dir(datas, cell):
    for d in datas:
        if R.has_coadds(d, cell):
            return d
    return None


def score(a):
    flags, psf = [], {}
    for d in a.search or []:
        f, p = flags_from_search(d)
        flags += f
        psf.update(p)
    if a.batch:
        f, p = flags_from_batch(a.batch, a.npz_root)
        flags += f
        psf.update(p)
    if a.cells:
        flags = [f for f in flags if f["cell"] in a.cells]
    seen, uniq = set(), []
    for f in flags:                                   # one record per host; first source wins
        k = "%s_%d" % (f["cell"], f["label"])
        if k not in seen:
            seen.add(k)
            uniq.append(f)
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {recid.from_disk(json.loads(l))["key"] for l in out.read_text().splitlines() if l.strip()}
    fh = open(out, "a")
    print(LABEL, "|", len(uniq), "flags,", len(done), "already scored", flush=True)
    for cell in sorted({f["cell"] for f in uniq}):
        todo = [f for f in uniq if f["cell"] == cell and "%s_%d" % (cell, f["label"]) not in done]
        if not todo:
            continue
        dd = coadd_dir(a.data or [], cell)
        ctx = V.CellContext(dd, cell, cache_dir=a.cache) if dd else None
        for f in todo:
            key = "%s_%d" % (cell, f["label"])
            t0 = time.time()
            if ctx is not None:
                c = V.cascade(ctx, f["x"], f["y"])
                src, pk = "coadds (" + dd + ")", "cell empirical PSF"
            else:
                if not Path(f["npz"]).exists():
                    print(key, "skipped: NPZ not present yet (rerun to resume)", flush=True)
                    continue
                files = set(np.load(f["npz"]).files)
                if "stack" not in files:            # off-edge cutout: search.py omits bands that fall off the image
                    rec = dict(f, key=key, label_note=LABEL, source="npz", psf_kind=None, seconds=0.0,
                               cascade={"stage1": {"status": "npz_incomplete (no stack; bands %s)" % sorted(files),
                                                   "score": None}, "gated": False, "ensemble": None})
                    fh.write(jdump(rec) + "\n")
                    fh.flush()
                    print(key, "| not scored: NPZ has no stack plane", sorted(files), flush=True)
                    continue
                nctx = FallbackNpzContext(f["npz"], cell, a.cache, psf.get(cell))
                fx, fy = f["x"] - round(f["x"]), f["y"] - round(f["y"])   # catalogue sub-pixel centre (D5)
                c = V.cascade(nctx, nctx.cell.x + fx, nctx.cell.y + fy)
                src, pk = nctx.source, nctx.psf_kind
            rec = dict(f, key=key, label_note=LABEL, source=src, psf_kind=pk, cascade=c, seconds=time.time() - t0)
            fh.write(jdump(rec) + "\n")
            fh.flush()
            e = c["ensemble"] or {}
            print(key, "|", pk, "| s1", round(c["stage1"].get("score") or 0, 1), "| gated", c["gated"],
                  "| ens", e.get("score"), e.get("theta_e"), e.get("counter_llr"), "| %.0f s" % rec["seconds"], flush=True)
        del ctx
    fh.close()


def features(r):
    c = r["cascade"]
    s1 = c["stage1"]
    e = c.get("ensemble") or {}
    ch = s1.get("checks") or {}
    g = bool(c.get("gated") and e and e.get("score") is not None)
    return {"key": r["key"], "origin": r.get("origin"), "mag_f146": r.get("mag_f146"),
            "v1_max_sn_int": r.get("v1_max_sn_int"), "psf_kind": r.get("psf_kind"),
            "gated": g,
            "rank_score": e["score"] if g else (s1.get("score") or -1e30),
            "dbic_median": e.get("score") if g else None, "dbic_stage1": s1.get("score"),
            "theta_e": e.get("theta_e") if g else s1.get("theta_e"),
            "counter_llr": e.get("counter_llr") if g else (ch.get("counter") or {}).get("llr"),
            "multiply_imaged": e.get("multiply_imaged") if g else ch.get("multiply_imaged"),
            "colour": e.get("colour") if g else (ch.get("colour") or {}).get("result"),
            "tangential": e.get("tangential") if g else (ch.get("tangential") or {}).get("result"),
            "curvature": e.get("curvature") if g else (ch.get("curvature") or {}).get("result"),
            "status": s1.get("status"), "seconds": r.get("seconds")}


def group_of(x):
    pk = x["psf_kind"] or ""
    if not pk:
        return "not_scored"
    return "fallback" if "fallback" in pk.lower() else "empirical"


GROUPS = [("empirical", "Empirical cell PSF (coadds, or NPZ with the cached cell PSF)"),
          ("fallback", "PSF-fallback: indicative only, not comparable"),
          ("not_scored", "Not scored (incomplete NPZ)")]


def rank(a):
    records = []
    for f in a.files:
        for l in Path(f).read_text().splitlines():
            if l.strip():
                records.append(recid.from_disk(json.loads(l)))
    out, lines = build_ranking(records, a.cache)
    Path(a.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(a.json).write_text(json.dumps(recid.to_disk(out), indent=1, default=float))
    for g, _ in GROUPS:
        print(g, out["groups"][g]["n"], "cells", len(out["groups"][g]["cells"]))
    print("unique", out["n_unique"], "of", out["n_records_before_dedup"], "records; new candidates",
          out["new_candidates"]["n"])
    print("recovered known lenses:", [(x["key"], x["known_id"], x["known_sep_as"])
                                      for x in out["recovered_known_lenses"]["rows"]])
    print("no position:", out["no_position"]["n"], "| catalogue status:", out["known_lens_catalogue_status"])
    print("known-lens controls (not field flags):", [x["key"] for x in out["known_lens_controls"]["rows"]])
    print("fallback cells:", " ".join(out["groups"]["fallback"]["cells"]))


def build_ranking(records, cache=None, known=None, known_status=None):
    """Ranked groups from score records. Records are de-duplicated by key (a later shard record wins), then
    field_controls.split_field separates new candidates, recovered catalogued known lenses (within
    FC.MATCH_RADIUS_AS), known-lens controls and records without a position. Only new candidates are ranked and
    counted as candidates; the other three go to their own sections."""
    if known is None:
        known, known_status = FC.load_known()
    dd = {}
    for r in records:
        dd[r["key"]] = r
    new, recovered, controls, nopos = FC.split_field(list(dd.values()), known, FC.MATCH_RADIUS_AS)
    recs = {r["key"]: r for r in new}
    ctl = {r["key"]: r for r in controls}
    others = {"recovered": recovered, "nopos": nopos}
    # psf_kind from the cell context's per-band psf_info (lead, 12 Dec), not from the coadd-vs-NPZ route
    changed = []
    for r in list(recs.values()) + list(ctl.values()) + recovered + nopos:
        if r.get("psf_kind") and "fallback" not in r["psf_kind"].lower() and cache:
            meta = Path(cache) / ("ctx_%s.json" % r["cell"])
            old = r["psf_kind"]
            if meta.exists():
                info = json.loads(meta.read_text())["psf_info"]
                gauss = sorted(b for b, v in info.items() if v.get("kind") != "empirical")
                if gauss:
                    r["psf_kind"] = "PSF-fallback (cell context PSF Gaussian in %s; %s)" % (",".join(gauss), old)
                    changed.append(r["key"])
            else:
                r["psf_kind"] = "PSF-fallback (UNVERIFIED: no ctx_%s.json to confirm; %s)" % (r["cell"], old)
                changed.append(r["key"])
    print("psf_kind relabelled:", len(changed), changed)
    allrows = [features(r) for r in recs.values()]
    for x in allrows:
        x["group"] = group_of(x)

    def f(v, p=1):
        return "-" if v is None else ("%.*f" % (p, v) if isinstance(v, float) else str(v))
    lines = ["# " + LABEL, "",
             "Each group is ranked separately and the groups are never merged. Within a group, gated hosts "
             "(stage-1 dBIC > 0) are ranked by the ensemble median dBIC and the rest by stage-1 dBIC. "
             "These are features only; no row is a detection.", ""]
    out = {"label": LABEL,
           "new_candidates": {"title": "New candidates: the only list ranked and counted as candidates; their PSF "
                                       "groups are in 'groups' and are never merged", "n": len(recs)},
           "groups": {}}
    lines += ["# New candidates (%d): the only list ranked and counted as candidates" % len(recs), ""]
    for g, title in GROUPS:
        rows = sorted([x for x in allrows if x["group"] == g], key=lambda x: -x["rank_score"])
        for i, x in enumerate(rows):
            x["rank"] = i + 1
        out["groups"][g] = {"title": title, "n": len(rows), "rows": rows,
                            "cells": sorted({x["key"].rsplit("_", 1)[0] for x in rows})}
        lines += ["## %s (%d hosts)" % (title, len(rows)), ""]
        if g == "fallback":
            lines += ["Cells (fetch the empirical PSF and err cutouts for these): " + ", ".join(out["groups"][g]["cells"]), ""]
        if not rows:
            lines += ["(none)", ""]
            continue
        lines += ["| rank | host | gated | median dBIC | stage-1 dBIC | theta_E | counter LLR | multi | colour | tang "
                  "| curv | PSF | origin |", "|" + "---|" * 13]
        for x in rows:
            lines.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                x["rank"], x["key"], "Y" if x["gated"] else "n", f(x["dbic_median"]), f(x["dbic_stage1"]),
                f(x["theta_e"], 3), f(x["counter_llr"]), x["multiply_imaged"], x["colour"], x["tangential"],
                x["curvature"], x["psf_kind"], Path(x["origin"] or "").name))
        lines += ["", "%d hosts; gated %d; mean %.0f s/host" % (
            len(rows), sum(x["gated"] for x in rows), np.mean([x["seconds"] or 0 for x in rows])), ""]
    crow = []
    for r in ctl.values():
        x = features(r)
        x.update(role=r.get("role"), control_of=r.get("control_of"))
        crow.append(x)
    out["known_lens_controls"] = {"title": "Known-lens controls: NOT field flags, never counted or ranked with them",
                                  "n": len(crow), "rows": crow}
    lines += ["## Known-lens controls (%d): not field flags; excluded from every ranking and count above" % len(crow), ""]
    for x in crow:
        lines.append("- %s (%s): median dBIC %s, theta_E %s, counter LLR %s, PSF %s" % (
            x["key"], x["control_of"], f(x["dbic_median"]), f(x["theta_e"], 3), f(x["counter_llr"]), x["psf_kind"]))
    rec_rows = []
    for r in recovered:
        x = features(r)
        x.update(role=r.get("role"), known_id=r.get("known_id"), known_type=r.get("known_type"),
                 known_source=r.get("known_source"), known_sep_as=r.get("known_sep_as"))
        rec_rows.append(x)
    rec_rows.sort(key=lambda x: -x["rank_score"])
    out["recovered_known_lenses"] = {"title": "Recovered known lenses (catalogued): not new candidates",
                                     "n": len(rec_rows), "rows": rec_rows}
    lines += ["", "## Recovered known lenses (catalogued) (%d): not new candidates" % len(rec_rows), ""]
    for x in rec_rows:
        lines.append("- %s = %s (%s, %s; sep %.2f\"): median dBIC %s, theta_E %s, PSF %s" % (
            x["key"], x["known_id"], x["known_source"], x["known_type"], x["known_sep_as"], f(x["dbic_median"]),
            f(x["theta_e"], 3), x["psf_kind"]))
    np_rows = [features(r) for r in nopos]
    out["no_position"] = {"title": "No position (no ra/dec): cannot be cross-matched; not candidates",
                          "n": len(np_rows), "rows": np_rows}
    lines += ["", "## No position (%d): not cross-matchable, not candidates" % len(np_rows), ""]
    lines += ["- %s: median dBIC %s" % (x["key"], f(x["dbic_median"])) for x in np_rows]
    out["match_radius_as"] = FC.MATCH_RADIUS_AS
    out["known_lens_catalogue_status"] = known_status
    out["n_records_before_dedup"] = len(records)
    out["n_unique"] = len(dd)
    lines += ["", "Cross-match radius %.1f\"; known-lens catalogue status: %s" % (FC.MATCH_RADIUS_AS,
                                                                            json.dumps(known_status))]
    out["psf_kind_relabelled"] = changed
    return out, lines


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--search", nargs="*")
    s.add_argument("--batch")
    s.add_argument("--npz-root")
    s.add_argument("--data", nargs="*")
    s.add_argument("--cache", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--cells", nargs="*")
    r = sub.add_parser("rank")
    r.add_argument("files", nargs="+")
    r.add_argument("--md", required=True)
    r.add_argument("--json", required=True)
    r.add_argument("--cache", help="v2work dir with ctx_<cell>.json: psf_kind is derived from its per-band psf_info")
    a = ap.parse_args()
    score(a) if a.cmd == "score" else rank(a)


if __name__ == "__main__":
    main()
