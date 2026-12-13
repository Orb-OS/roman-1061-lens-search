"""Centring acceptance test (D6): rescore hosts with the catalogue start shifted by 0, +-0.3 and +-0.6 px in x and in y
(9 runs per host). The verdict (detected, confirmed) must hold at every offset.

  python offset_test.py --data DIR --cache DIR --search DIR --hosts cell_label [cell_label ...] --out FILE.jsonl
  python offset_test.py --summary FILE.jsonl
"""
import argparse
import json
from pathlib import Path

import v2core as V
import rescore as R

OFFSETS = [(0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.6, 0.0), (-0.6, 0.0), (0.0, 0.3), (0.0, -0.3), (0.0, 0.6), (0.0, -0.6)]


def run(a):
    flags = {"%s_%d" % (f["cell"], f["label"]): f for f in R.flagged(a.search)}
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(json.loads(l)["key"], tuple(json.loads(l)["offset"])) for l in out.read_text().splitlines() if l.strip()}
    fh = open(out, "a")
    bycell = {}
    for k in a.hosts:
        bycell.setdefault(k.rsplit("_", 1)[0], []).append(k)
    for cell, keys in bycell.items():
        ctx = V.CellContext(a.data, cell, cache_dir=a.cache)
        for k in keys:
            f = flags[k]
            for ox, oy in OFFSETS:
                if a.only and [ox, oy] not in a.only:
                    continue
                if (k, (ox, oy)) in done:
                    continue
                if a.cascade:
                    c = V.cascade(ctx, f["x"] + ox, f["y"] + oy)
                    d = V.decide_cascade(c, T=a.T, Tc=a.Tc)
                    e = c["ensemble"] or {}
                    r = dict(c["stage1"])
                    r["seconds"] = sum((x.get("seconds") or 0) for x in [c["stage1"]]) if not e else None
                    rec = {"key": k, "offset": [ox, oy], "version": V.VERSION, "mode": "cascade", "T": a.T, "Tc": a.Tc, "decision": d,
                           "gated": c["gated"], "score": e.get("score", r.get("score")),
                           "theta_e": e.get("theta_e", r.get("theta_e")), "ensemble": e,
                           "checks": {"multiply_imaged": e.get("multiply_imaged"), "counter": e.get("counter"),
                                      "counter_llr": e.get("counter_llr"), "colour": e.get("colour"),
                                      "tangential": e.get("tangential"), "curvature": e.get("curvature")},
                           "stage1": c["stage1"]}
                    fh.write(json.dumps(rec, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)) + "\n")
                    fh.flush()
                    print(k, ox, oy, "gated", c["gated"], "median dBIC", e.get("score"), "thetaE", e.get("theta_e"),
                          "LLR", e.get("counter_llr"), d, flush=True)
                    continue
                r = V.process(ctx, f["x"] + ox, f["y"] + oy)
                d = {"detected": V.decide(r, a.T)["detected"], "confirmed": V.decide(r, a.Tc, a.rule)["confirmed"]}
                ch = r.get("checks", {})
                rec = {"key": k, "offset": [ox, oy], "version": V.VERSION, "decision": d, "score": r.get("score"),
                       "theta_e": r.get("theta_e"), "theta_e_sigma": r.get("theta_e_sigma"),
                       "checks": {c: (ch.get(c) or {}).get("result") if isinstance(ch.get(c), dict) else ch.get(c)
                                  for c in ("multiply_imaged", "counter", "colour", "tangential", "curvature")},
                       "seconds": r.get("seconds"), "res": r}
                fh.write(json.dumps(rec, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)) + "\n")
                fh.flush()
                print(k, ox, oy, "dBIC %.0f" % (r.get("score") or 0), "thetaE", r.get("theta_e"), d, rec["checks"], flush=True)
        del ctx
    fh.close()


def summary(a):
    recs = [json.loads(l) for l in Path(a.summary).read_text().splitlines() if l.strip()]
    for k in dict.fromkeys(r["key"] for r in recs):
        rs = [r for r in recs if r["key"] == k]
        print("\n%s (%s)" % (k, rs[0].get("version")))
        print("| offset (px) | dBIC | theta_E | det | conf | counter | LLR | colour | tang | curv |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for r in rs:
            c = r["checks"]
            llr = c.get("counter_llr")
            print("| %+.1f, %+.1f | %.0f | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["offset"][0], r["offset"][1], r["score"] or 0,
                "%.3f" % r["theta_e"] if r["theta_e"] is not None else "-",
                "Y" if r["decision"]["detected"] else "n", "Y" if r["decision"]["confirmed"] else "n",
                c.get("counter"), "%.1f" % llr if llr is not None else "-", c.get("colour"), c.get("tangential"),
                c.get("curvature")))
        from collections import Counter
        for lev in ("detected", "confirmed"):
            c = Counter(r["decision"][lev] for r in rs)
            v, n = c.most_common(1)[0]
            print("%s: %s at %d of %d offsets (%s)" % (lev, v, n, len(rs), "PASS >= 8/9" if n >= 8 else "FAIL < 8/9"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--cache")
    ap.add_argument("--search")
    ap.add_argument("--hosts", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--summary")
    ap.add_argument("--T", type=float, default=1000.0)
    ap.add_argument("--Tc", type=float, default=500.0)
    ap.add_argument("--rule", default=None)
    ap.add_argument("--only", nargs="*", type=lambda t: [float(v) for v in t.split(",")], default=None,
                    help="run only these offsets, e.g. 0,0.6")
    ap.add_argument("--cascade", action="store_true", help="D7: score with v2core.cascade / decide_cascade")
    a = ap.parse_args()
    summary(a) if a.summary else run(a)


if __name__ == "__main__":
    main()
