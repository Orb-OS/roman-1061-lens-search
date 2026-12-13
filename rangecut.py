"""Ranged-read cutouts from NASA Roman WFI L3 skycell coadds (programme 1061) without downloading the whole file.

MAST has no Roman L3 cutout service yet and each coadd is ~0.5 GB ASDF. S3 serves Range GETs (206), so this module
reads only: the file tail (ASDF block index), the YAML tree, the target block header, the lz4 chunk headers up to the
rows needed, and the compressed chunks that cover those rows. See RANGECUT_METHOD.md.

Network policy is fetch.py's, imported and not edited: product_url() (anchored name regex AND pinned inventory),
_check_url() on the first URL and on every final URL (exact hosts mast.stsci.edu and
stpubdata.s3.us-east-1.amazonaws.com, https/443 only), the strict-redirect proxy-free _OPENER, the generic
User-Agent, >= MIN_GAP_S between request starts, bounded retries with backoff and a per-run request cap.
Every HTTP attempt is logged to a JSONL ledger (url, range, status, bytes, sha256 of the bytes).

The first request of a file goes to the MAST download URL and follows its 302 to S3; the resolved S3 URL (checked
by _check_url and required to end in the product name) is reused for later ranges, with If-Match on the S3 ETag so
every range comes from the same object version.

YAML is parsed with asdf's own loader (asdf.yamlutil.load_tree, a SafeLoader subclass that leaves custom tags as
inert Tagged nodes). Only the meta.wcs subtree is then converted with asdf's installed gwcs/astropy converters, so
the cutout uses the product's own gwcs, exactly as cell.py does.

Usage (library):  cutout(filename, ra, dec, size_px, err=False) -> dict
"""
import hashlib
import io
import json
import os
import re
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

import fetch

ASDF_MAGIC = b"#ASDF"
BLOCK_MAGIC = b"\xd3BLK"
INDEX_HEADER = b"#ASDF BLOCK INDEX"
YAML_END_RE = re.compile(rb"\r?\n\.\.\.((\r?\n)|$)")
TAIL_BYTES = 65536
HEAD_STEP = 1 << 20                  # YAML extension step when the file has no block index
MAX_TREE_BYTES = 64 << 20            # refuse absurd YAML trees
BLOCK_HDR_FMT = ">I4sQQQ16s"         # flags, compression, allocated, used, data_size, checksum (asdf _block/io.py)
BLOCK_HDR_SIZE = struct.calcsize(BLOCK_HDR_FMT)
DEFAULT_CAP = 300
MAX_ATTEMPTS = 3
BACKOFF_S = (30, 60, 120)
DEFAULT_LEDGER = Path(os.environ.get("RANGECUT_LEDGER", "rangecut-ledger.jsonl"))

_PACE = [0.0]
_COUNT = {"requests": 0, "cap": DEFAULT_CAP}


class RangeError(Exception):
    pass


def set_request_cap(n):
    _COUNT["cap"] = int(n)


def requests_used():
    return _COUNT["requests"]


# ---------------------------------------------------------------------------------------------------- readers
class LocalReader:
    """Same interface as HttpRangeReader over a local file (offline tests and local verification)."""

    def __init__(self, path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self.name = self.path.name
        self.bytes_read = 0
        self.requests = 0

    def get(self, start, end):
        """Bytes [start, end) (end exclusive)."""
        if not (0 <= start < end <= self.size):
            raise RangeError("bad range %d-%d of %d" % (start, end, self.size))
        with open(self.path, "rb") as f:
            f.seek(start)
            b = f.read(end - start)
        self.bytes_read += len(b)
        self.requests += 1
        return b


class HttpRangeReader:
    """Ranged GETs of one pinned-inventory product through fetch.py's policy and opener."""

    def __init__(self, name, ledger=DEFAULT_LEDGER):
        self.name = name
        self.mast_url = fetch.product_url(name)          # refuses names outside the regex or the pinned inventory
        self.size = fetch.load_inventory()[name]["size"]
        if not self.size:
            raise RangeError("inventory has no size for %s" % name)
        self.url = None                                  # resolved S3 URL after the first 302
        self.etag = None
        self.ledger = Path(ledger)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.bytes_read = 0
        self.requests = 0

    def _log(self, rec):
        with open(self.ledger, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _pace(self):
        if _COUNT["requests"] >= _COUNT["cap"]:
            raise fetch.Refused("rangecut request cap %d reached" % _COUNT["cap"])
        wait = fetch.MIN_GAP_S - (time.monotonic() - _PACE[0])
        if wait > 0:
            time.sleep(wait)
        _PACE[0] = time.monotonic()

    def get(self, start, end):
        """Bytes [start, end) (end exclusive), via one Range GET; retried with backoff on transient failure."""
        if not (0 <= start < end <= self.size):
            raise RangeError("bad range %d-%d of %d" % (start, end, self.size))
        want = end - start
        rng = "bytes=%d-%d" % (start, end - 1)
        err = None
        for attempt in range(MAX_ATTEMPTS):
            self._pace()
            url = self.url or self.mast_url
            hops = 1 if self.url else 2                  # the MAST hop and its 302 count as two requests
            _COUNT["requests"] += hops
            self.requests += hops
            t0 = fetch.now()
            rec = {"t": t0, "name": self.name, "url": url, "range": rng, "attempt": attempt + 1}
            try:
                fetch._check_url(url)
                hdr = {"User-Agent": fetch.UA, "Accept-Encoding": "identity", "Range": rng}
                if self.etag:
                    hdr["If-Match"] = self.etag
                req = urllib.request.Request(url, headers=hdr)
                with fetch._OPENER.open(req, timeout=120) as r:
                    final = r.geturl()
                    fetch._check_url(final)
                    if not final.split("?")[0].endswith("/" + self.name):
                        raise fetch.Refused("final URL does not name the product: %s" % final)
                    if r.status != 206:
                        raise RangeError("expected 206, got %s" % r.status)
                    cr = r.headers.get("Content-Range", "")
                    exp = "bytes %d-%d/%d" % (start, end - 1, self.size)
                    if cr != exp:
                        raise RangeError("Content-Range %r != %r" % (cr, exp))
                    etag = r.headers.get("ETag")
                    body = r.read(want + 1)
                if len(body) != want:
                    raise RangeError("got %d bytes, wanted %d" % (len(body), want))
                if self.etag is None:
                    self.etag = etag
                if self.url is None:
                    self.url = final
                self.bytes_read += want
                rec.update(status=206, final_url=final, bytes=want, sha256=hashlib.sha256(body).hexdigest(),
                           etag=etag, run_requests=_COUNT["requests"])
                self._log(rec)
                return body
            except Exception as e:
                err = "%s: %s" % (type(e).__name__, str(e)[:300])
                rec.update(event="fail", error=err)
                self._log(rec)
                if isinstance(e, fetch.Refused) or (isinstance(e, urllib.error.HTTPError) and e.code in (403, 404,
                                                                                                         412, 416)):
                    raise
                if attempt == MAX_ATTEMPTS - 1:
                    break
                time.sleep(BACKOFF_S[attempt])
        raise RangeError("range %s failed after %d attempts: %s" % (rng, MAX_ATTEMPTS, err))


# ---------------------------------------------------------------------------------------------------- ASDF layout
class Product:
    """Lazy ranged view of one ASDF file: tree, block index, per-block lz4 chunk table, compressed-chunk cache."""

    def __init__(self, reader):
        self.r = reader
        self.tail = None
        self.head = None
        self.block_offsets = None
        self.tree = None
        self._wcs = None
        self.blocks = {}          # source -> dict(header..., data_start, chunks=[(file_off, comp_len, u_off, u_len)])
        self._chunk_cache = {}    # (source, chunk index) -> bytes "[len][payload]"

    # -- block index (file tail) -------------------------------------------------------------------------------
    def read_tail(self):
        if self.tail is None:
            n = min(TAIL_BYTES, self.r.size)
            self.tail = self.r.get(self.r.size - n, self.r.size)
            i = self.tail.rfind(INDEX_HEADER)
            if i >= 0:
                import yaml
                body = self.tail[i + len(INDEX_HEADER):]
                offs = yaml.safe_load(body.decode("ascii"))
                if isinstance(offs, list) and offs and all(isinstance(o, int) for o in offs):
                    if offs != sorted(offs) or offs[-1] >= self.r.size:
                        raise RangeError("implausible block index")
                    self.block_offsets = offs
        return self.tail

    # -- YAML tree ---------------------------------------------------------------------------------------------
    def read_tree(self):
        if self.tree is not None:
            return self.tree
        self.read_tail()
        if self.block_offsets:
            end = self.block_offsets[0]
            if end > MAX_TREE_BYTES:
                raise RangeError("YAML tree larger than %d bytes" % MAX_TREE_BYTES)
            head = self.r.get(0, end)
            m = YAML_END_RE.search(head)
        else:                                           # no index: extend until the YAML end marker
            head, m = b"", None
            while m is None:
                if len(head) >= min(MAX_TREE_BYTES, self.r.size):
                    raise RangeError("no YAML end marker within %d bytes" % len(head))
                head += self.r.get(len(head), min(len(head) + HEAD_STEP, self.r.size))
                m = YAML_END_RE.search(head)
        if not head.startswith(ASDF_MAGIC):
            raise RangeError("not an ASDF file")
        self.head = head
        self.yaml_end = m.end()
        import asdf.yamlutil as yu                      # SafeLoader subclass: custom tags stay inert Tagged nodes
        self.tree = yu.load_tree(io.BytesIO(head[:m.end()]))
        if not self.block_offsets:
            self._walk_block_headers(m.end())
        return self.tree

    def _walk_block_headers(self, pos):
        """Fallback when no block index: hop block header to block header from the end of the tree."""
        offs = []
        while pos + 6 <= self.r.size:
            h = self.r.get(pos, min(pos + 6 + BLOCK_HDR_SIZE, self.r.size))
            if h[:4] != BLOCK_MAGIC:
                break
            hsize = struct.unpack(">H", h[4:6])[0]
            allocated = struct.unpack(BLOCK_HDR_FMT, h[6:6 + BLOCK_HDR_SIZE])[2]
            offs.append(pos)
            pos += 6 + hsize + allocated
        self.block_offsets = offs

    def wcs(self):
        if self._wcs is None:
            import asdf
            import asdf.yamlutil as yu
            node = self.read_tree()["roman"]["meta"]["wcs"]
            self._wcs = yu.tagged_tree_to_custom_tree(node, asdf.AsdfFile())
        return self._wcs

    def array_node(self, key):
        node = self.read_tree()["roman"][key]
        src = node["source"]
        if not isinstance(src, int):
            raise RangeError("external or streamed array %r not supported" % (src,))
        return dict(source=src, datatype=node["datatype"], byteorder=node["byteorder"],
                    shape=[int(s) for s in node["shape"]], offset=int(node.get("offset", 0) or 0),
                    strides=node.get("strides"))

    # -- block header and lz4 chunk table ----------------------------------------------------------------------
    def block(self, source):
        if source in self.blocks:
            return self.blocks[source]
        self.read_tree()
        off = self.block_offsets[source]
        h = self.r.get(off, min(off + 6 + BLOCK_HDR_SIZE + 8, self.r.size))   # + first chunk's 8-byte header
        if h[:4] != BLOCK_MAGIC:
            raise RangeError("no block magic at %d" % off)
        hsize = struct.unpack(">H", h[4:6])[0]
        flags, comp, allocated, used, data_size, checksum = struct.unpack(BLOCK_HDR_FMT, h[6:6 + BLOCK_HDR_SIZE])
        b = dict(offset=off, header_size=hsize, flags=flags, compression=comp.rstrip(b"\0").decode("ascii"),
                 allocated=allocated, used=used, data_size=data_size, checksum=checksum.hex(),
                 data_start=off + 6 + hsize, chunks=[], walked=0)
        if flags & 1:
            raise RangeError("streamed block not supported")
        if b["compression"] not in ("", "lz4"):
            raise RangeError("compression %r not supported by rangecut" % b["compression"])
        b["prefetched"] = h[6 + hsize:] if hsize == BLOCK_HDR_SIZE else b""
        self.blocks[source] = b
        return b

    def _chunk_header(self, b, pos):
        pre = b.pop("prefetched", b"")
        if pos == b["data_start"] and len(pre) >= 8:
            return pre[:8]
        return self.r.get(pos, min(pos + 8, b["data_start"] + b["used"]))

    def _register(self, b, pos, hdr):
        """Record one lz4 chunk from its 8 header bytes: 4-byte big-endian compressed length (asdf framing), then
        lz4.block's 4-byte little-endian stored uncompressed size (first bytes of the payload)."""
        if len(hdr) < 8:
            raise RangeError("truncated chunk header at %d" % pos)
        clen = struct.unpack(">I", hdr[:4])[0]
        ulen = struct.unpack("<I", hdr[4:8])[0]
        u_off = b["chunks"][-1][2] + b["chunks"][-1][3] if b["chunks"] else 0
        if clen < 5 or pos + 4 + clen > b["data_start"] + b["used"] or ulen == 0 or u_off + ulen > b["data_size"]:
            raise RangeError("implausible lz4 chunk at %d: clen %d ulen %d" % (pos, clen, ulen))
        b["chunks"].append((pos, clen, u_off, ulen))
        b["walked"] = pos + 4 + clen

    def chunks_covering(self, source, u_start, u_end):
        """Walk chunk headers (small ranged reads) only as far as needed; return chunk indices covering
        uncompressed bytes [u_start, u_end)."""
        b = self.block(source)
        if b["compression"] != "lz4":
            raise RangeError("not an lz4 block")
        while not b["chunks"] or b["chunks"][-1][2] + b["chunks"][-1][3] < u_end:
            pos = b["walked"] or b["data_start"]
            if pos >= b["data_start"] + b["used"]:
                raise RangeError("ran out of chunks before byte %d" % u_end)
            self._register(b, pos, self._chunk_header(b, pos))
        return [i for i, c in enumerate(b["chunks"]) if c[2] < u_end and c[2] + c[3] > u_start]

    def fetch_chunks(self, source, idx):
        """Fetch the compressed bytes of contiguous chunks idx (one range per run), plus the next chunk's 8-byte header
        so the walk advances for free. Returns {i: b"[len][payload]"}."""
        b = self.blocks[source]
        need = [i for i in idx if (source, i) not in self._chunk_cache]
        runs, cur = [], []
        for i in need:
            if cur and i != cur[-1] + 1:
                runs.append(cur)
                cur = []
            cur.append(i)
        if cur:
            runs.append(cur)
        for run in runs:
            first, last = b["chunks"][run[0]], b["chunks"][run[-1]]
            start, stop = first[0], last[0] + 4 + last[1]
            data_end = b["data_start"] + b["used"]
            extra = min(8, data_end - stop) if run[-1] == len(b["chunks"]) - 1 else 0
            buf = self.r.get(start, stop + extra)
            for i in run:
                c = b["chunks"][i]
                self._chunk_cache[(source, i)] = buf[c[0] - start:c[0] - start + 4 + c[1]]
            if extra == 8:
                self._register(b, stop, buf[-8:])
        return {i: self._chunk_cache[(source, i)] for i in idx}

    def read_rows(self, key, y0, y1):
        """Rows [y0, y1) of 2-D array roman.<key>, exact dtype/byte order, decoded with asdf's own lz4 decompressor."""
        a = self.array_node(key)
        ny, nx = a["shape"]
        dt = np.dtype(a["datatype"]).newbyteorder("<" if a["byteorder"] == "little" else ">")
        if a["strides"] not in (None, [nx * dt.itemsize, dt.itemsize]):
            raise RangeError("non-contiguous array not supported")
        if not (0 <= y0 < y1 <= ny):
            raise RangeError("rows %d-%d outside 0-%d" % (y0, y1, ny))
        row = nx * dt.itemsize
        u0, u1 = a["offset"] + y0 * row, a["offset"] + y1 * row
        b = self.block(a["source"])
        if a["offset"] + ny * row > b["data_size"]:
            raise RangeError("array larger than its block")
        if b["compression"] == "":
            raw = self.r.get(b["data_start"] + u0, b["data_start"] + u1)
        else:
            idx = self.chunks_covering(a["source"], u0, u1)
            comp = self.fetch_chunks(a["source"], idx)
            c0, cl = b["chunks"][idx[0]], b["chunks"][idx[-1]]
            span = cl[2] + cl[3] - c0[2]
            out = np.empty(span, dtype=np.uint8)
            n = _lz4_decompress([comp[i] for i in idx], out)
            if n != span:
                raise RangeError("decompressed %d bytes, expected %d" % (n, span))
            raw = out[u0 - c0[2]:u1 - c0[2]].tobytes()
        return np.frombuffer(raw, dtype=dt).reshape(y1 - y0, nx)


def _lz4_decompress(chunks, out):
    """asdf's own Lz4Compressor.decompress over a list of "[4-byte BE len][lz4.block payload]" chunks."""
    try:
        from asdf._compression import Lz4Compressor
        return Lz4Compressor().decompress(chunks, out)
    except ImportError:                                  # private module moved: same framing, done by hand
        import lz4.block
        n = 0
        for c in chunks:
            d = lz4.block.decompress(c[4:])
            out[n:n + len(d)] = np.frombuffer(d, np.uint8)
            n += len(d)
        return n


# ---------------------------------------------------------------------------------------------------- cutouts
_PRODUCTS = {}


def product(filename, ledger=DEFAULT_LEDGER, local=None):
    """Cached Product per filename. local: path to read instead of the network (tests / verification)."""
    key = (filename, str(local))
    if key not in _PRODUCTS:
        _PRODUCTS[key] = Product(LocalReader(local) if local else HttpRangeReader(filename, ledger))
    return _PRODUCTS[key]


def window(x, y, size_px, shape):
    """Cutout bounds as in cell.py: centre pixel round(x), round(y); x0 = xi - size_px // 2, width size_px."""
    xi, yi = int(round(float(x))), int(round(float(y)))
    x0, y0 = xi - size_px // 2, yi - size_px // 2
    x1, y1 = x0 + size_px, y0 + size_px
    ny, nx = shape
    if x0 < 0 or y0 < 0 or x1 > nx or y1 > ny:
        raise RangeError("cutout %d:%d,%d:%d falls off the %dx%d image" % (y0, y1, x0, x1, ny, nx))
    return x0, x1, y0, y1


def cutout(filename, ra, dec, size_px, err=False, ledger=DEFAULT_LEDGER, local=None):
    """Exact pixels of roman.data (and roman.err if err=True) around (ra, dec) from one coadd, by ranged reads.

    Returns dict: data, err (or None), x, y (product gwcs inverse), x0, y0, size_px, bytes, requests (this call)."""
    p = product(filename, ledger, local)
    b0, r0 = p.r.bytes_read, p.r.requests
    x, y = p.wcs().invert(ra, dec)
    shape = p.array_node("data")["shape"]
    x0, x1, y0, y1 = window(x, y, size_px, shape)
    data = p.read_rows("data", y0, y1)[:, x0:x1].copy()
    e = p.read_rows("err", y0, y1)[:, x0:x1].copy() if err else None
    return {"data": data, "err": e, "x": float(x), "y": float(y), "x0": x0, "y0": y0, "size_px": size_px,
            "bytes": p.r.bytes_read - b0, "requests": p.r.requests - r0}
