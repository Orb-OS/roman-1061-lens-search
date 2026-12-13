"""Build a blind review set: v1-flagged cards mixed with injected-arc positives and unflagged non-lenses, under
opaque IDs in shuffled order. The reviewer sees only <out>/cards/*.png. The key goes to <out>/KEY.json, which the
reviewer must not be given (instructed by Ops; Method step 6).

Usage: python blind_set.py --data DATA --search SEARCHDIR --cell 054m53x60y62 --out DIR [--n-inj 12] [--n-neg 12]
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

import calibrate
import cards
import cell as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--search", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-inj", type=int, default=12)
    ap.add_argument("--n-neg", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261213)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "cards").mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(a.seed)
    items = []
    for p in sorted(Path(a.search, "review").glob("*/*.png")):
        items.append({"kind": "flag", "src": str(p), "tag": p.stem})
    # positives and negatives from one training cell, hosts that v1 did not flag
    srch = json.loads(Path(a.search, "search-%s.json" % a.cell).read_text())
    flagged = {h["label"] for h in srch["hosts"] if h.get("passes_v1")}
    cl = C.Cell(a.data, a.cell)
    cat = C.load_catalogue(cl.catfile)
    psf = srch["summary"]["psf"]
    hosts = [i for i in C.select_hosts(cat) if int(cat["label"][i]) not in flagged]
    pick = rng.choice(hosts, size=a.n_inj + a.n_neg, replace=False)
    half = int(round(C.HALF_AS / cl.pix))
    tmp = out / "_tmp"
    tmp.mkdir()
    for k, i in enumerate(pick):
        x, y = float(cat["x_centroid"][i]), float(cat["y_centroid"][i])
        rec = {"label": int(cat["label"][i]), "cell": a.cell, "mag_f146": float(cat["kron_abmag"][i])}
        path = tmp / ("%d.png" % k)
        if k < a.n_inj:
            te, mag = float(rng.choice([0.8, 1.2, 1.8])), float(rng.choice([21.0, 21.5, 22.0]))
            stamps, _, prm = calibrate.injected_stamps(cl, psf, te, mag, rng, half)
            ok = cards.make_card(cl, x, y, str(path), inject=stamps)
            rec.update(kind="injected", theta_e=te, mag_src=mag, params={k2: float(v) for k2, v in prm.items()})
        else:
            ok = cards.make_card(cl, x, y, str(path))
            rec.update(kind="non_lens_unflagged")
        if ok:
            rec["src"] = str(path)
            items.append(rec)
    order = rng.permutation(len(items))
    key = []
    for n, j in enumerate(order):
        it = items[j]
        bid = "R%03d" % (n + 1)
        shutil.copyfile(it["src"], out / "cards" / (bid + ".png"))
        it = dict(it, blind_id=bid, sha256=hashlib.sha256((out / "cards" / (bid + ".png")).read_bytes()).hexdigest())
        key.append(it)
    shutil.rmtree(tmp)
    (out / "KEY.json").write_text(json.dumps({"seed": a.seed, "items": key}, indent=1))
    print(len(key), "cards:", sum(k["kind"] == "flag" for k in key), "flags,",
          sum(k["kind"] == "injected" for k in key), "injected,", sum(k["kind"] == "non_lens_unflagged" for k in key),
          "non-lenses")


if __name__ == "__main__":
    main()
