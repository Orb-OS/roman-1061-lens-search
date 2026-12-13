"""Paced, resumable fetch of named public Roman programme-1061 skycell products from MAST, with SHA-256 receipts.

Standard library only. Network policy (Security disposition N1-N3, N6, 11 Dec 2026):
- every hop (first request and each redirect) must be https on port 443 to a host in exactly ALLOWED_HOSTS;
  IP literals, userinfo, other ports and http downgrades are refused; at most MAX_REDIRECTS redirects;
- TLS verification on (default context); environment proxies ignored; no cookies or credentials sent;
- a product name must fullmatch the anchored NAME_RE AND be in the pinned inventory; it is URL-encoded;
- request starts >= MIN_GAP_S apart across threads; <= MAX_ATTEMPTS per file; >= 30 s pause after a failure;
  at most REQUEST_CAP requests per process; generic User-Agent.
Byte count checked against the inventory while reading (a longer body is cut off and refused), atomic rename,
receipt JSON per file, append-only ledger. A file whose receipt hash still matches is skipped (resume). An
optional wall-clock deadline is enforced before each attempt and inside the read loop.

Usage:
  python fetch.py --dest DIR --names NAME [NAME ...]
  python fetch.py --dest DIR --select "f146_coadd,f146_cat" [--cells 054m53x60y60,...] [--max-bytes N]
"""
import argparse
import hashlib
import ipaddress
import json
import os
import re
import ssl
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
INVENTORY = next((p for p in (HERE / "inventory" / "1061-skycell-products.json", HERE / "1061-skycell-products.json")
                  if p.exists()), HERE / "inventory" / "1061-skycell-products.json")   # flat layout for Apple M2 Max Mac jobs
URL = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/"
UA = "Roman-archival-evaluation/1.2"
NAME_RE = re.compile(r"r01061_p_v\d{14}_054m53x\d\dy\d\d_f\d{3}_(coadd\.asdf|cat\.parquet|segm\.asdf)")
ALLOWED_HOSTS = frozenset({"mast.stsci.edu", "stpubdata.s3.us-east-1.amazonaws.com"})   # exact set, every hop
MAX_REDIRECTS = 2                   # N1: at most 3 requests per attempt (first + 2 redirects)
MIN_GAP_S = 4.0
MAX_ATTEMPTS = 6
BACKOFF_S = (30, 60, 120, 240, 480, 600)
REQUEST_CAP = 1000                  # total HTTP requests (attempts) per process; a 30-cell batch needs ~180
CHUNK = 1 << 20
ATTEMPT_MAX_S = 1800                # total time cap per attempt (a slow-drip body cannot outlast it)
_PACE_LOCK = threading.Lock()
_PACE = [0.0]
_REQUESTS = [0]
_LEDGER_LOCK = threading.Lock()
_INV = {}


class Refused(ValueError):
    """Policy refusal: never retried."""


class DeadlineReached(Exception):
    pass


def _check_url(url):
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower().rstrip(".")      # exact match, case-insensitive, trailing dot normalised
    try:
        ipaddress.ip_address(host.strip("[]"))
        is_ip = True
    except ValueError:
        is_ip = False
    if (u.scheme != "https" or is_ip or host not in ALLOWED_HOSTS or u.port not in (None, 443)
            or u.username is not None or u.password is not None or "@" in u.netloc):
        raise Refused("refusing non-allowed URL: %s://%s" % (u.scheme, u.netloc))
    return host


class _StrictRedirect(urllib.request.HTTPRedirectHandler):
    """Follow at most MAX_REDIRECTS redirects, each checked against the policy before it is followed."""
    max_redirections = MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(urllib.parse.urljoin(req.full_url, newurl))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# No ProxyHandler from the environment (empty mapping), no cookie processor, default verified TLS context.
_OPENER = urllib.request.OpenerDirector()
for _h in (urllib.request.ProxyHandler({}), urllib.request.UnknownHandler(), urllib.request.HTTPDefaultErrorHandler(),
           _StrictRedirect(), urllib.request.HTTPErrorProcessor(),
           urllib.request.HTTPSHandler(context=ssl.create_default_context())):
    _OPENER.add_handler(_h)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def load_inventory():
    if not _INV:
        _INV.update({p["filename"]: p for p in json.loads(INVENTORY.read_text())})
    return _INV


def product_url(name):
    if not NAME_RE.fullmatch(name) or name not in load_inventory():
        raise Refused("refusing product name outside the regex or the pinned inventory: %r" % name)
    return URL + urllib.parse.quote(name, safe="")


def _log(ledger, rec):
    with _LEDGER_LOCK:
        ledger.write(json.dumps(rec) + "\n")
        ledger.flush()


def fetch_one(name, size, dest, ledger, last_start, deadline=None):
    """Return (info, last_start). info has "error" on failure. deadline: absolute time.time() or None."""
    url = product_url(name)
    out, rec = dest / name, dest / (name + ".json")
    if out.exists() and rec.exists():
        try:
            info = json.loads(rec.read_text())
            if info.get("bytes") == out.stat().st_size and sha_file(out) == info.get("sha256"):
                return info, last_start
        except (OSError, ValueError):
            pass                             # unreadable receipt or file: fetch again
    err = None
    tmp = dest / ("." + name + ".partial")
    for attempt in range(MAX_ATTEMPTS):
        with _PACE_LOCK:                    # shared across streams: request starts are >= MIN_GAP_S apart
            wait = MIN_GAP_S - (time.monotonic() - _PACE[0])
            if wait > 0:
                time.sleep(wait)
            if deadline and time.time() > deadline:
                return {"name": name, "error": "DeadlineReached: before attempt %d" % (attempt + 1)}, last_start
            if _REQUESTS[0] >= REQUEST_CAP:
                return {"name": name, "error": "Refused: request cap %d reached" % REQUEST_CAP}, last_start
            _REQUESTS[0] += 1
            _PACE[0] = last_start = time.monotonic()
        t0 = now()
        try:
            _check_url(url)
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            with _OPENER.open(req, timeout=120) as r:
                host = _check_url(r.geturl())
                h, n = hashlib.sha256(), 0
                with open(tmp, "wb") as f:
                    t_att = time.time()
                    while b := r.read1(CHUNK):
                        n += len(b)
                        if time.time() - t_att > ATTEMPT_MAX_S:
                            raise ValueError("attempt exceeded %d s" % ATTEMPT_MAX_S)
                        if size and n > size:
                            raise ValueError("body exceeds inventory size %d" % size)
                        if deadline and time.time() > deadline:
                            raise DeadlineReached("during read")
                        f.write(b)
                        h.update(b)
                    f.flush()
                    os.fsync(f.fileno())
            if size and n != size:
                raise ValueError("byte count %d differs from inventory %d" % (n, size))
            os.replace(tmp, out)
            info = {"name": name, "bytes": n, "sha256": h.hexdigest(), "inventory_bytes": size, "started": t0,
                    "finished": now(), "attempt": attempt + 1, "final_host": host,
                    "mast_checksum": "not compared (UNVERIFIED: no MAST-published checksum used)"}
            rec.write_text(json.dumps(info, indent=1))
            _log(ledger, {"event": "ok", **info})
            return info, last_start
        except Exception as e:  # recorded; policy refusals and the deadline end the file, others back off
            err = type(e).__name__ + ": " + str(e)[:300]
            _log(ledger, {"event": "fail", "name": name, "started": t0, "attempt": attempt + 1, "error": err})
            if tmp.exists():
                tmp.unlink()
            if isinstance(e, (Refused, DeadlineReached)) or attempt == MAX_ATTEMPTS - 1:
                break
            pause = BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)]
            if deadline and time.time() + pause > deadline:
                err += " (deadline: no further attempts)"
                break
            time.sleep(pause)
    return {"name": name, "error": err}, last_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--select", default="")
    ap.add_argument("--cells", default="")
    ap.add_argument("--max-bytes", type=int, default=260_000_000_000)
    a = ap.parse_args()
    inv = load_inventory()
    names = list(a.names)
    if a.select:
        kinds = a.select.split(",")
        cells = set(filter(None, a.cells.split(",")))
        for fn in sorted(inv):
            m = NAME_RE.fullmatch(fn)
            if not m:
                continue
            kind = fn.split("_")[4] + "_" + m.group(1).split(".")[0]
            if kind in kinds and (not cells or fn.split("_")[3] in cells):
                names.append(fn)
    for n in names:
        product_url(n)                       # refuse the whole selection before any request
    total = sum(inv[n]["size"] or 0 for n in names)
    if total > a.max_bytes:
        raise SystemExit("selection %d bytes exceeds --max-bytes %d" % (total, a.max_bytes))
    a.dest.mkdir(parents=True, exist_ok=True)
    print("fetching %d files, %.2f GB" % (len(names), total / 1e9), flush=True)
    last, bad = 0.0, []
    with open(a.dest / "fetch-ledger.jsonl", "a") as ledger:
        for i, n in enumerate(names):
            info, last = fetch_one(n, inv[n]["size"], a.dest, ledger, last)
            print(i + 1, n, info.get("sha256", info.get("error")), flush=True)
            if "error" in info:
                bad.append(n)
    print("done; failures:", len(bad))
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
