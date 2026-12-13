"""Candidate checks against public sources (instructed by Ops; Method step 4).
For each candidate: SIMBAD cone (any object type, 10"), VizieR cone (all catalogues, 5"), and Legacy Surveys DR10
colour cutouts (grz JPEG, 0.262"/px; plus a residual-model view) saved for visual comparison. Every response is
hashed. Downloads go to --dl (keep it separate from code); nothing downloaded is executed.

Usage: python candcheck.py --cands cands.json --dl DIR --out results.json
"""
import argparse
import csv
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = "Roman-archival-evaluation/1.2"
SIMBAD = ("https://simbad.cds.unistra.fr/simbad/sim-tap/sync", "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync")
VIZIER = ("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", "https://vizier.cds.unistra.fr/viz-bin/asu-tsv")  # CDS asu-tsv returned 404 on 11 Dec
LEGACY = "https://www.legacysurvey.org/viewer/cutout.jpg"


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def simbad_cone(ra, dec, r_as=10.0):
    q = ("SELECT main_id, ra, dec, otype, DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', %f, %f)) * 3600 AS sep "
         "FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', %f, %f, %f)) = 1 ORDER BY sep"
         % (ra, dec, ra, dec, r_as / 3600))
    err = None
    for base in SIMBAD:
        try:
            raw = get(base + "?" + urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)))
            rows = list(csv.DictReader(io.StringIO(raw.decode())))
            return {"source": base, "sha256": hashlib.sha256(raw).hexdigest(),
                    "rows": [{"id": r["main_id"], "type": r["otype"], "sep_as": round(float(r["sep"]), 2)} for r in rows]}
        except Exception as e:
            err = repr(e)[:200]
            time.sleep(3)
    return {"error": err}


def vizier_cone(ra, dec, r_as=5.0):
    params = {"-c": "%f %f" % (ra, dec), "-c.rs": "%g" % r_as, "-out.max": "200", "-out": "_RA _DE",
              "-oc.form": "d", "-sort": "_r"}
    raw, err, used = None, None, None
    for base in VIZIER:
        try:
            raw, used = get(base + "?" + urllib.parse.urlencode(params), timeout=180), base
            if b"QUERY_STATUS=ERROR" in raw:          # mirror up but its database unreachable
                err, raw = "VizieR QUERY_STATUS=ERROR at " + base, None
                continue
            break
        except Exception as e:
            err = repr(e)[:200]
    if raw is None:
        return {"error": err}
    cats, cur = {}, None
    for line in raw.decode(errors="replace").splitlines():
        if line.startswith("#Table") or line.startswith("#Name:"):
            cur = line.split(None, 1)[1].strip() if " " in line else line
        elif line and not line.startswith("#") and not line.startswith("-") and cur:
            p = line.split("\t")
            try:
                float(p[0]), float(p[1])
                cats[cur] = cats.get(cur, 0) + 1
            except (ValueError, IndexError):
                pass
    return {"source": used, "sha256": hashlib.sha256(raw).hexdigest(), "catalogues": cats}


def legacy(ra, dec, path, layer):
    q = urllib.parse.urlencode({"ra": "%.6f" % ra, "dec": "%.6f" % dec, "layer": layer, "pixscale": 0.262,
                                "size": 64})
    try:
        raw = get(LEGACY + "?" + q)
    except Exception as e:
        return {"error": repr(e)[:200]}
    if not raw.startswith(b"\xff\xd8"):
        return {"error": "not a JPEG"}
    path.write_bytes(raw)
    return {"file": path.name, "layer": layer, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--dl", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dl = Path(a.dl)
    dl.mkdir(parents=True, exist_ok=True)
    res = []
    for c in json.loads(Path(a.cands).read_text()):
        r = {"id": c["id"], "ra": c["ra"], "dec": c["dec"], "simbad_10as": simbad_cone(c["ra"], c["dec"])}
        time.sleep(2)
        r["vizier_5as"] = vizier_cone(c["ra"], c["dec"])
        time.sleep(2)
        r["legacy_dr10"] = legacy(c["ra"], c["dec"], dl / (c["id"] + "_ls-dr10.jpg"), "ls-dr10")
        time.sleep(2)
        r["legacy_dr10_resid"] = legacy(c["ra"], c["dec"], dl / (c["id"] + "_ls-dr10-resid.jpg"), "ls-dr10-resid")
        time.sleep(2)
        res.append(r)
        print(c["id"], "simbad", len(r["simbad_10as"].get("rows", [])), "vizier",
              len(r["vizier_5as"].get("catalogues", {})), "legacy", "error" not in r["legacy_dr10"], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
