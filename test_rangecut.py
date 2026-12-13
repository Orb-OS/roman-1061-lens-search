"""Tests for rangecut.py.

Offline (always): chunk walking, lz4 framing, row reads across chunk boundaries, uncompressed blocks, files without a
block index, header sanity checks and the URL/name policy, on small ASDF files written locally with asdf.

Online gate (only when RANGECUT_ONLINE=1): ranged cutouts from MAST/S3 compared bit-for-bit with the same pixels of
the local full coadds, for every band of one cell. Environment:
  RANGECUT_ONLINE=1  RANGECUT_DATA=<dir of full coadds>  RANGECUT_CELL=054m53x63y64  RANGECUT_OUT=<results dir>
  RANGECUT_CAP=300 (run request cap)
Run: python -m unittest test_rangecut -v   (with the approved scratch venv)
"""
import json
import math
import os
import struct
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import fetch
import rangecut as rc


def _write(path, data, err, compression="lz4", block_size=4096, index=True):
    import asdf
    import gwcs
    from astropy.modeling import models
    w = gwcs.WCS(models.Identity(2), input_frame="detector", output_frame="world")
    af = asdf.AsdfFile({"roman": {"data": data, "err": err, "meta": {"wcs": w}}})
    kw = dict(include_block_index=index)
    if compression:
        kw.update(all_array_compression=compression, compression_kwargs={"compression_block_size": block_size})
    af.write_to(path, **kw)


def _arrays(ny=300, nx=200, seed=1):
    g = np.random.default_rng(seed)
    d = g.normal(size=(ny, nx)).astype(np.float32)
    d[g.random((ny, nx)) < 0.05] = np.nan
    d[:7] = 0.0                                          # compressible rows make chunk lengths vary
    e = np.abs(g.normal(size=(ny, nx))).astype(np.float32)
    return d, e


class TestOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d, cls.e = _arrays()
        cls.path = os.path.join(cls.tmp.name, "small_lz4.asdf")
        _write(cls.path, cls.d, cls.e)

    @classmethod
    def tearDownClass(cls):
        rc._PRODUCTS.clear()
        cls.tmp.cleanup()

    def prod(self, path=None):
        return rc.Product(rc.LocalReader(path or self.path))

    def test_chunk_table_matches_asdf_framing(self):
        p = self.prod()
        a = p.array_node("data")
        nbytes = self.d.nbytes
        p.chunks_covering(a["source"], 0, nbytes)       # walk everything
        b = p.blocks[a["source"]]
        self.assertEqual(b["compression"], "lz4")
        self.assertEqual(len(b["chunks"]), math.ceil(nbytes / 4096))
        self.assertEqual(sum(c[3] for c in b["chunks"]), nbytes)
        self.assertEqual(b["chunks"][-1][0] + 4 + b["chunks"][-1][1], b["data_start"] + b["used"])
        for c in b["chunks"][:-1]:
            self.assertEqual(c[3], 4096)

    def test_lazy_walk_stops_early(self):
        p = self.prod()
        p.read_rows("data", 0, 3)
        self.assertEqual(len(p.blocks[0]["chunks"]), 1 + 1)   # chunk 0 plus the free next header

    def test_rows_bit_identical_everywhere(self):
        p = self.prod()
        row = self.d.shape[1] * 4
        for k in range(1, math.ceil(self.d.nbytes / 4096)):
            y = (k * 4096) // row
            y0, y1 = max(0, y - 1), min(self.d.shape[0], y + 2)
            got = p.read_rows("data", y0, y1)
            self.assertEqual(got.tobytes(), self.d[y0:y1].tobytes(), k)
        self.assertEqual(p.read_rows("err", 0, 300).tobytes(), self.e.tobytes())

    def test_cutout_api_and_nan_positions(self):
        r = rc.cutout("small", 120.2, 33.4, 21, err=True, local=self.path)
        exp = self.d[33 - 10:33 + 11, 120 - 10:120 + 11]
        self.assertEqual((r["x0"], r["y0"]), (110, 23))
        self.assertTrue(np.array_equal(r["data"], exp, equal_nan=True))
        self.assertEqual(r["data"].tobytes(), exp.tobytes())
        self.assertEqual(r["err"].tobytes(), self.e[23:44, 110:131].tobytes())
        with self.assertRaises(rc.RangeError):
            rc.cutout("small", 5, 5, 21, local=self.path)

    def test_uncompressed_and_no_index(self):
        for comp, index in ((None, True), ("lz4", False)):
            path = os.path.join(self.tmp.name, "v_%s_%s.asdf" % (comp, index))
            _write(path, self.d, self.e, compression=comp, index=index)
            p = self.prod(path)
            self.assertEqual(p.read_rows("data", 40, 90).tobytes(), self.d[40:90].tobytes())
            self.assertEqual(p.read_rows("err", 250, 300).tobytes(), self.e[250:300].tobytes())
            self.assertEqual(len(p.block_offsets), 2)

    def test_corrupt_chunk_header_refused(self):
        p = self.prod()
        p.block(0)
        b = p.blocks[0]
        with self.assertRaises(rc.RangeError):
            p._register(b, b["data_start"], struct.pack(">I", 10 ** 9) + struct.pack("<I", 4096))
        with self.assertRaises(rc.RangeError):
            p._register(b, b["data_start"], struct.pack(">I", 100) + struct.pack("<I", 10 ** 9))

    def test_policy_refuses_unknown_names_without_network(self):
        for bad in ("../etc/passwd", "r01061_p_v01001001007001_054m53x63y64_f146_coadd.asdf?x=1",
                    "r01061_p_v99999999999999_054m53x99y99_f146_coadd.asdf"):
            with self.assertRaises(fetch.Refused):
                rc.HttpRangeReader(bad)

    def test_request_cap(self):
        old = dict(rc._COUNT)
        try:
            rc._COUNT.update(requests=5, cap=5)
            name = next(n for n in fetch.load_inventory() if n.endswith("_coadd.asdf"))
            with self.assertRaises(fetch.Refused):
                rc.HttpRangeReader(name, ledger=os.path.join(self.tmp.name, "l.jsonl"))._pace()
        finally:
            rc._COUNT.update(old)


# ------------------------------------------------------------------------------------------------- online gate
BANDS = ("f062", "f106", "f146", "f158", "f213")
LENS = ("L003345", 52.3968394, -52.3332963)
SIZE = 147                                               # cell.py's 4" half-size cutout at 0.055"/px


def _local_files(data_dir, cell):
    out = {}
    for b in BANDS:
        hits = sorted(Path(data_dir).glob("r01061_p_v*_%s_%s_coadd.asdf" % (cell, b)))
        if hits:
            out[b] = hits[0]
    return out


@unittest.skipUnless(os.environ.get("RANGECUT_ONLINE") == "1", "online gate: set RANGECUT_ONLINE=1")
class TestOnlineGate(unittest.TestCase):
    def test_gate(self):
        import asdf
        import pyarrow.parquet as pq
        data_dir = Path(os.environ["RANGECUT_DATA"])
        cell = os.environ.get("RANGECUT_CELL", "054m53x63y64")
        out = Path(os.environ.get("RANGECUT_OUT", "."))
        out.mkdir(parents=True, exist_ok=True)
        rc.set_request_cap(int(os.environ.get("RANGECUT_CAP", "300")))
        ledger = out / "rangecut-ledger.jsonl"
        files = _local_files(data_dir, cell)
        self.assertEqual(sorted(files), sorted(BANDS), "cell lacks a band")
        ref = files["f146"]
        with asdf.open(ref, lazy_load=True, memmap=False) as af:
            w = af.tree["roman"]["meta"]["wcs"]
            # chunk-boundary position: the row where lz4 chunk 12 starts, from the local file's own chunk table
            lp = rc.Product(rc.LocalReader(ref))
            lp.chunks_covering(lp.array_node("data")["source"], 0, 12 * 4194304 + 1)
            yb = lp.blocks[lp.array_node("data")["source"]]["chunks"][12][2] / 20000.0
            ra_b, dec_b = (float(v) for v in w(2500.0, math.floor(yb)))
        cat = pq.read_table(sorted(data_dir.glob("r01061_p_v*_%s_f146_cat.parquet" % cell))[0]).to_pydict()
        g = np.random.default_rng(20261211)
        hosts = []
        for i in g.permutation(len(cat["ra"])):
            ra, dec = cat["ra"][i], cat["dec"][i]
            if ra is None or not np.isfinite(ra):
                continue
            with asdf.open(ref, lazy_load=True, memmap=False) as af:
                x, y = af.tree["roman"]["meta"]["wcs"].invert(ra, dec)
            if 200 < x < 4800 and 200 < y < 4800:
                hosts.append(("host_cat%d" % i, float(ra), float(dec)))
            if len(hosts) == 2:
                break
        positions = [LENS] + hosts + [("chunk_boundary_12", ra_b, dec_b)]
        results, ok = [], True
        for band in BANDS:
            local = files[band]
            name = local.name
            with asdf.open(local, lazy_load=False, memmap=False) as af:
                full = np.array(af.tree["roman"]["data"])
                full_err = np.array(af.tree["roman"]["err"]) if band == "f146" else None
                lw = af.tree["roman"]["meta"]["wcs"]
                lpos = {p[0]: lw.invert(p[1], p[2]) for p in positions}
            p = rc.product(name, ledger)
            req0 = rc.requests_used()
            t_band = time.monotonic()
            for pid, ra, dec in positions:
                t0, q0 = time.monotonic(), rc.requests_used()
                r = rc.cutout(name, ra, dec, SIZE, err=(band == "f146"), ledger=ledger)
                y0, x0 = r["y0"], r["x0"]
                exp = full[y0:y0 + SIZE, x0:x0 + SIZE]
                same_pos = (r["x"], r["y"]) == tuple(float(v) for v in lpos[pid])
                eq = bool(np.array_equal(r["data"], exp, equal_nan=True))
                bit = r["data"].tobytes() == exp.tobytes()
                nan_same = bool(np.array_equal(np.isnan(r["data"]), np.isnan(exp)))
                err_bit = None
                if r["err"] is not None:
                    err_bit = r["err"].tobytes() == full_err[y0:y0 + SIZE, x0:x0 + SIZE].tobytes()
                b = p.blocks[p.array_node("data")["source"]]
                u0, u1 = y0 * 20000, (y0 + SIZE) * 20000
                spans = [i for i, c in enumerate(b["chunks"]) if c[2] < u1 and c[2] + c[3] > u0]
                rec = {"band": band, "position": pid, "ra": ra, "dec": dec, "x": r["x"], "y": r["y"], "x0": x0,
                       "y0": y0, "size_px": SIZE, "chunks_spanned": spans, "same_pixel_position_as_local": same_pos,
                       "array_equal_nan": eq, "bit_identical": bit, "nan_positions_equal": nan_same,
                       "err_bit_identical": err_bit, "n_nan": int(np.isnan(exp).sum()),
                       "bytes_this_call": r["bytes"], "requests_this_call": rc.requests_used() - q0,
                       "seconds_this_call": round(time.monotonic() - t0, 1), "file_bytes": p.r.size}
                results.append(rec)
                print(json.dumps(rec), flush=True)
                ok &= eq and bit and nan_same and same_pos and err_bit in (None, True)
                if pid.startswith("chunk_boundary"):
                    ok &= len(spans) >= 2
            # same product: remote first and last 64 KB equal the local file's
            with open(local, "rb") as f:
                lhead = f.read(65536)
                f.seek(-65536, 2)
                ltail = f.read()
            same_product = p.head[:65536] == lhead and p.tail == ltail and p.r.size == local.stat().st_size
            ok &= same_product
            brec = {"band": band, "file": name, "file_bytes": p.r.size, "bytes_fetched_band": p.r.bytes_read,
                    "requests_band": rc.requests_used() - req0, "seconds_band": round(time.monotonic() - t_band, 1),
                    "head_tail_64k_match": same_product, "yaml_bytes": len(p.head),
                    "chunks_walked": len(p.blocks[0]["chunks"]) if 0 in p.blocks else None, "etag": p.r.etag}
            results.append(brec)
            print(json.dumps(brec), flush=True)
            del full, full_err
        summary = {"gate": "PASS" if ok else "FAIL", "requests_total": rc.requests_used(), "cell": cell}
        results.append(summary)
        (out / "gate_results.json").write_text(json.dumps(results, indent=1))
        print(json.dumps(summary))
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
