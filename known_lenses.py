"""Field-wide known-lens list for the Abell 3128 Roman footprint: SIMBAD lens object types + ECLIPSE (all grades)
+ VizieR catalogues whose description mentions gravitational lenses (cone over the field box).
Standard library only. Writes inventory/known-lenses.json with source receipts.
"""
import csv
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOX = (51.99, 53.35, -53.14, -52.02)          # RA min/max, Dec min/max of the 118 F146 skycells
UA = "Roman-archival-evaluation/1.1"
SIMBAD = ("https://simbad.cds.unistra.fr/simbad/sim-tap/sync", "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync")
LENS_OTYPES = ("gLe", "gLS", "LeI", "LeG", "LeQ")


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def simbad():
    q = ("SELECT main_id, ra, dec, otype FROM basic WHERE otype IN (%s) AND ra BETWEEN %f AND %f AND dec BETWEEN %f AND %f"
         % (",".join("'%s'" % o for o in LENS_OTYPES), BOX[0], BOX[1], BOX[2], BOX[3]))
    for base in SIMBAD:
        try:
            raw = get(base + "?" + urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)))
            rows = list(csv.DictReader(io.StringIO(raw.decode())))
            return {"source": base, "query": q, "sha256": hashlib.sha256(raw).hexdigest(),
                    "rows": [{"id": r["main_id"], "ra": float(r["ra"]), "dec": float(r["dec"]), "type": r["otype"]}
                             for r in rows]}
        except Exception as e:  # try mirror
            err = repr(e)
            time.sleep(3)
    return {"error": err}


def vizier():
    """VizieR: list catalogues matching 'gravitational lens' keywords, then box-query each for rows in the field."""
    base = "https://vizier.cds.unistra.fr/viz-bin/asu-tsv"
    ra0, de0 = (BOX[0] + BOX[1]) / 2, (BOX[2] + BOX[3]) / 2
    params = {"-c": "%f %f" % (ra0, de0), "-c.bd": "%fx%f" % ((BOX[1] - BOX[0]) * 0.61, BOX[3] - BOX[2]),
              "-words": "lens", "-out.max": "5000", "-out": "_RA _DE", "-oc.form": "d"}
    try:
        raw = get(base + "?" + urllib.parse.urlencode(params), timeout=300)
    except Exception as e:
        return {"error": repr(e)}
    rows, cat = [], None
    for line in raw.decode(errors="replace").splitlines():
        if line.startswith("#RESOURCE") or line.startswith("#Table"):
            cat = line
        if line and not line.startswith("#") and not line.startswith("-"):
            p = line.split("\t")
            try:
                rows.append({"catalogue": cat, "ra": float(p[0]), "dec": float(p[1])})
            except (ValueError, IndexError):
                pass
    return {"source": base, "params": params, "sha256": hashlib.sha256(raw).hexdigest(), "rows": rows}


def eclipse():
    p = HERE / "inventory" / "eclipse-in-footprint.json"
    return {"source": "ECLIPSE_object_catalogue.csv, Zenodo 19654904 (sha256 of zip 5486e828...)",
            "rows": [{"id": r["Unique_Identifier"], "ra": float(r["RA_obj"]), "dec": float(r["DEC_obj"]),
                      "type": "ECLIPSE grade " + r["Expert_Grade"]} for r in json.loads(p.read_text())]}


def main():
    out = {"box": BOX, "simbad": simbad(), "vizier": vizier(), "eclipse": eclipse()}
    (HERE / "inventory" / "known-lenses.json").write_text(json.dumps(out, indent=1))
    for k in ("simbad", "vizier", "eclipse"):
        print(k, out[k].get("error") or len(out[k]["rows"]))


if __name__ == "__main__":
    main()
