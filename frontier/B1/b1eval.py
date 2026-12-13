"""B1 freeze and evaluation (predeclared bars of PREDECLARATION_B1_B2.md, section B1).

  python -I b1eval.py freeze            threshold from calibration nulls -> freeze_B1.json (refuses to overwrite)
  python -I b1eval.py evaluate          T1-T4 from the result files -> results_B1.json
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b1core as B      # noqa: E402
import b1split as S     # noqa: E402
import numpy as np      # noqa: E402

OUT = Path(r"<WORKDIR>\frontier\B1")
HERE = Path(__file__).resolve().parent
FREEZE = OUT / "freeze_B1.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def null_hosts(path, split):
    recs = [json.loads(l) for l in open(path)]
    out, n_edge, n_excl, n_patch, n_patch_excl = [], 0, 0, 0, 0
    for r in recs:
        if r["meta"]["split"] != split:
            continue
        n_patch += 1
        if r["meta"]["lens_excluded"]:
            n_patch_excl += 1
            n_excl += len(r["hosts"])
            continue
        for h in r["hosts"]:
            if h["edge"]:
                n_edge += 1
                continue
            out.append(dict(key=h["key"], score=h["score"], seg=h["seg"], patch=r["name"]))
    return out, dict(n_patches=n_patch, n_patches_lens_excluded=n_patch_excl, n_hosts_lens_excluded=n_excl,
                     n_hosts_edge=n_edge, n_hosts=len(out))


def cmd_freeze(a):
    if FREEZE.exists():
        raise SystemExit("freeze record exists; refusing to overwrite: %s" % FREEZE)
    hosts, st = null_hosts(OUT / "cal_nulls.jsonl", "calibration")
    cells = sorted({h["key"].rsplit("_", 1)[0] for h in hosts})
    if cells != sorted(S.CAL_CELLS):
        raise SystemExit("calibration incomplete: %s" % cells)
    sc = np.array([h["score"] for h in hosts])
    T = float(np.quantile(sc, 0.99))
    frozen = dict(params=B.PARAMS, threshold=T, rule="flag if host score > threshold",
                  quantile="numpy.quantile(scores, 0.99), linear", calibration=st,
                  calibration_flag_rate=float((sc > T).mean()), n_zero=int((sc == 0).sum()))
    fro = json.dumps(frozen, sort_keys=True)
    rec = dict(frozen=frozen, frozen_sha256=hashlib.sha256(fro.encode()).hexdigest(), params_sha256=B.params_sha256(),
               created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               files={p: sha(HERE / p) for p in ("b1core.py", "b1split.py", "run_b1.py", "b1eval.py", "DESIGN.md")},
               calibration_results=dict(file="cal_nulls.jsonl", sha256=sha(OUT / "cal_nulls.jsonl")),
               predeclaration=dict(file="frontier/PREDECLARATION_B1_B2.md",
                                   sha256=sha(HERE.parent / "PREDECLARATION_B1_B2.md")))
    FREEZE.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print("threshold %.3f from %d calibration hosts; frozen sha256 %s; record sha256 %s" % (
        T, len(sc), rec["frozen_sha256"], sha(FREEZE)))


def cmd_evaluate(a):
    fr = json.loads(FREEZE.read_text())
    T = fr["frozen"]["threshold"]
    assert hashlib.sha256(json.dumps(fr["frozen"], sort_keys=True).encode()).hexdigest() == fr["frozen_sha256"]
    res = dict(threshold=T, freeze_record_sha256=sha(FREEZE), frozen_sha256=fr["frozen_sha256"],
               code_now={p: sha(HERE / p) for p in ("b1core.py", "b1split.py", "run_b1.py")},
               code_at_freeze=fr["files"])
    res["code_unchanged_since_freeze"] = all(res["code_now"][p] == fr["files"][p] for p in res["code_now"])
    # T1
    ho = OUT / "heldout_nulls.jsonl"
    if ho.exists():
        hosts, st = null_hosts(ho, "heldout")
        sc = np.array([h["score"] for h in hosts])
        k, n = int((sc > T).sum()), len(sc)
        wl = wilson(k, n)
        res["T1"] = dict(k=k, n=n, rate=k / n if n else None, wilson95=wl, stats=st,
                         per_cell={c: [int(sum(1 for h in hosts if h["key"].startswith(c) and h["score"] > T)),
                                       int(sum(1 for h in hosts if h["key"].startswith(c)))] for c in S.HELD_CELLS},
                         pass_=bool(n and k / n <= 0.02 and wl[1] <= 0.04),
                         null_quantiles={q: float(np.quantile(sc, q)) for q in (0.5, 0.9, 0.99)})
        held_scores = sc
    else:
        held_scores = None
    # T2
    ip = OUT / "t2_injections.jsonl"
    if ip.exists():
        rows = []
        for line in open(ip):
            r = json.loads(line)
            sc = {h["key"]: h for h in r["hosts"]}
            for m in r["meta"]["injections"]:
                h = sc["inj%04d" % m["id"]]
                rows.append(dict(id=m["id"], set=m["set"], theta_e=m["theta_e"], mag=m["mag_f146"], arc_sn=m["arc_sn"],
                                 score=h["score"], edge=h["edge"], hit=bool(h["score"] > T)))
        rows = [r for r in rows if not r["edge"]]
        sim = [r for r in rows if r["set"] == "sim"]
        real = [r for r in rows if r["set"] == "real"]

        def rec(rs):
            k, n = sum(r["hit"] for r in rs), len(rs)
            return dict(k=int(k), n=n, recall=k / n if n else None, wilson95=wilson(k, n))
        bright = [r for r in sim if r["arc_sn"] >= 20]
        res["T2"] = dict(bright_sn20=rec(bright), all_sim=rec(sim), real_like=rec(real),
                         by_theta={str(te): rec([r for r in sim if r["theta_e"] == te]) for te in S.THETA_SIM},
                         by_mag={"%.1f-%.1f" % (lo, lo + 0.5): rec([r for r in sim if lo <= r["mag"] < lo + 0.5])
                                 for lo in np.arange(21.5, 25.0, 0.5)},
                         arc_sn_quantiles=[float(np.quantile([r["arc_sn"] for r in sim], q)) for q in (0.05, 0.5, 0.95)],
                         n_edge_dropped=None, pass_=None)
        b = res["T2"]["bright_sn20"]
        res["T2"]["pass_"] = bool(b["n"] and b["recall"] >= 0.5)
        res["T2"]["score_quantiles_sim"] = [float(np.quantile([r["score"] for r in sim], q)) for q in (0.1, 0.5, 0.9)]
        t2rows = rows
    else:
        t2rows = None
    # T3
    cp = OUT / "t3_cohort.jsonl"
    if cp.exists():
        recs = [json.loads(l) for l in open(cp)]
        coh = [(r["name"], r["hosts"][0]["score"]) for r in recs if not r["meta"].get("crosscheck")]
        cross = [(r["name"], r["hosts"][0]["score"]) for r in recs if r["meta"].get("crosscheck")]
        coh.sort(key=lambda t: -t[1])
        names = [c[0] for c in coh]
        tgt = "054m53x59y62_46"
        rank = names.index(tgt) + 1 if tgt in names else None
        ties = sum(1 for c in coh if c[1] == dict(coh).get(tgt)) if rank else None
        n = len(coh)
        res["T3"] = dict(rank=rank, n=n, score=dict(coh).get(tgt), ties_at_score=ties, top5pct_max_rank=int(np.floor(0.05 * n)) if n else None,
                         pass_=bool(rank is not None and rank <= max(1, int(np.floor(0.05 * n))) and ties == 1),
                         above_frozen_threshold=bool(dict(coh).get(tgt, 0) > T), crosscheck=cross,
                         top10=coh[:10])
    # T4
    vp = OUT / "t4_v2.jsonl"
    if vp.exists() and held_scores is not None and t2rows is not None:
        v = [json.loads(l) for l in open(vp)]
        vn = [r for r in v if r["meta"]["kind"] == "null" and r["status"] == "ok"]
        vi = {r["meta"]["id"]: r for r in v if r["meta"]["kind"] == "inj"}
        vscore = lambda r: (r.get("score") or 0.0) if (r and r.get("status") == "ok" and not r.get("screened")) else -np.inf
        ns = np.array([vscore(r) for r in vn])
        rate = res["T1"]["rate"]
        Tv = float(np.quantile(ns, 1 - rate)) if len(ns) else None
        sim = [r for r in t2rows if r["set"] == "sim"]
        both = [r for r in sim if r["id"] in vi and vi[r["id"]]["status"] == "ok"]
        b1h = {r["id"] for r in both if r["hit"]}
        v2h = {r["id"] for r in both if vscore(vi[r["id"]]) > Tv}
        res["T4"] = dict(v2_null_n=len(ns), v2_null_flag_rate=float((ns > Tv).mean()) if len(ns) else None,
                         v2_threshold=Tv, matched_rate=rate, n_injections_compared=len(both),
                         b1_recall=len(b1h) / max(1, len(both)), v2_recall=len(v2h) / max(1, len(both)),
                         b1_wilson=wilson(len(b1h), len(both)), v2_wilson=wilson(len(v2h), len(both)),
                         b1_only=len(b1h - v2h), v2_only=len(v2h - b1h), both=len(b1h & v2h),
                         v2_errors=sum(1 for r in v if r["status"] not in ("ok",) and not str(r["status"]).startswith("edge")))
    out = OUT / "results_B1.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ("top10", "crosscheck", "by_mag")})
                      for k, v in res.items()}, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd")
    sp.add_parser("freeze")
    sp.add_parser("evaluate")
    a = ap.parse_args()
    {"freeze": cmd_freeze, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
