"""B1 diagnostics (report only, no pass bars): does the frozen score respond to injected arcs at all?

  paired: injected-host score minus the same host's held-out null score (same frozen code, no injection)
  auc:    P(null host score < injected host score) against all held-out null hosts
Written after the T2 run; it changes no test, threshold or bar.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np      # noqa: E402

OUT = Path(r"<WORKDIR>\frontier\B1")


def main():
    nulls = {}
    for line in open(OUT / "heldout_nulls.jsonl"):
        r = json.loads(line)
        for h in r["hosts"]:
            if not h["edge"] and not r["meta"]["lens_excluded"]:
                nulls[h["key"]] = h["score"]
    ns = np.sort(np.array(list(nulls.values())))
    rows = []
    for line in open(OUT / "t2_injections.jsonl"):
        r = json.loads(line)
        sc = {h["key"]: h for h in r["hosts"]}
        for m in r["meta"]["injections"]:
            h = sc["inj%04d" % m["id"]]
            if h["edge"]:
                continue
            base = nulls.get("%s_%d" % (m["cell"], m["label"]))
            rows.append(dict(set=m["set"], te=m["theta_e"], sn=m["arc_sn"], mag=m["mag_f146"], s=h["score"], base=base))
    out = {}
    for name, sel in (("sim", lambda r: r["set"] == "sim"), ("real", lambda r: r["set"] == "real")):
        rs = [r for r in rows if sel(r)]
        s = np.array([r["s"] for r in rs])
        auc = float(np.mean(np.searchsorted(ns, s, side="left") / len(ns))) if len(rs) else None
        pr = [r for r in rs if r["base"] is not None]
        d = np.array([r["s"] - r["base"] for r in pr])
        bins = {}
        for lo, hi in ((0, 20), (20, 100), (100, 300), (300, 1e9)):
            b = [r for r in pr if lo <= r["sn"] < hi]
            if b:
                dd = np.array([r["s"] - r["base"] for r in b])
                bins["%g-%g" % (lo, hi)] = dict(n=len(b), frac_up=float((dd > 0).mean()), median_delta=float(np.median(dd)),
                                               auc=float(np.mean(np.searchsorted(ns, [r["s"] for r in b]) / len(ns))))
        out[name] = dict(n=len(rs), auc_vs_heldout_nulls=auc, n_paired=len(pr),
                         frac_score_up=float((d > 0).mean()) if len(d) else None,
                         median_delta=float(np.median(d)) if len(d) else None, by_arc_sn=bins,
                         spearman_score_vs_arcsn=_spearman([r["sn"] for r in rs], [r["s"] for r in rs]))
    (OUT / "diag_B1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def _spearman(a, b):
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    main()
