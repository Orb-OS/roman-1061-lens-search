# Ranged-read cutouts from Roman WFI L3 coadds (rangecut.py)

Research code for the Roman lens search, instructed by Ops, 11 Dec 2026. No installs, accounts or spend.

## Why it is needed

MAST has no cutout service for Roman L3 skycell coadds yet. Each coadd is one ASDF file of about 505-517 MB, so a
4-arcsecond cutout of one band costs a full download: about 2.5 GB for five bands. The files sit on public S3
(`stpubdata.s3.us-east-1.amazonaws.com/roman/public/1061/L3/`, reached through the MAST download 302), and S3 serves
HTTP Range requests (206). If we know where the needed pixels are stored in the file, we can fetch only those bytes.

## How it works

An L3 coadd is an ASDF file. It holds a YAML tree (1.4-4.6 MB in the files checked), then six binary blocks
(`data`, `weight`, `context`, `err`, `var_rnoise`, `var_poisson`), then a block index. Each block is lz4-compressed.
The `data` block is 5000 x 5000 float32 (100,000,000 bytes raw, about 100.39 MB stored).

1. **Tail.** One 64 KB range of the file end holds the ASDF block index, the byte offset of each block.
2. **YAML tree.** One range from byte 0 to the first block's offset holds the whole tree. If a file has no index,
   the reader extends 1 MB at a time until the YAML end marker. The tree is parsed with asdf's own loader
   (`asdf.yamlutil.load_tree`, a PyYAML SafeLoader subclass that leaves custom tags as inert nodes). That gives
   `roman.data.source` (block number), datatype, byte order and shape. Only the `meta.wcs` subtree is then converted
   with asdf's installed gwcs converters, so positions come from the product's own gwcs, as in `cell.py`.
3. **Block header.** One small range reads the block header (magic, compression `lz4`, used and data sizes).
4. **lz4 chunk walk.** asdf writes lz4 blocks as a run of chunks: a 4-byte big-endian compressed length, then an
   `lz4.block` payload whose first 4 bytes are its little-endian uncompressed size (asdf `_compression.py`,
   `Lz4Compressor`; default chunk 4 MiB = 4,194,304 bytes = 209.7 image rows). Reading 8 bytes at each chunk start
   gives its stored length and its uncompressed length, and so its place in the uncompressed array. The walk stops
   as soon as it reaches the last row needed. The 8 bytes after any fetched chunk are taken in the same request, so
   the walk advances for free.
5. **Pixels.** The chunks covering the cutout rows are fetched in one range per contiguous run. They are decoded with
   asdf's own `Lz4Compressor.decompress`, and the rows and columns are sliced out. The result is the exact stored
   float32 array.

**Network hygiene.** The code reuses `fetch.py` by import: `product_url()` (name must match the anchored regex and the
pinned inventory), `_check_url()` on every first and final URL, the strict-redirect, proxy-free `_OPENER`, the
generic User-Agent, and at least 4 s between request starts. It also has bounded retries with backoff, a per-run
request cap (default 300) and a JSONL ledger of every attempt (url, range, status, bytes, sha256). The first request
follows the MAST 302 to S3. The resolved S3 URL must end in the product name, and it is reused for later ranges
with `If-Match` on the S3 ETag, so every range comes from one object version. Each response must be 206 with
exactly the requested `Content-Range` and the inventory's total size.

## Measured cost (gate, cell 054m53x63y64, 147 x 147 px cutouts)

**Gate: PASS, 11 Dec 2026.** The cutouts were compared with the local full coadds. All 20 cutouts (5 bands x 4
positions) were bit-identical (`tobytes()` equal and `np.array_equal(equal_nan=True)`), and so was the f146 err
array at all 4 positions. The four positions were the known lens L003345, two random catalogue hosts, and one
cutout straddling the boundary between lz4 chunks 11 and 12. The gwcs pixel position was identical to the local
file's at every position. In all five bands the remote file's first and last 64 KB and its size matched the local
file. There were 154 HTTP attempts, counted as 159 because each MAST 302 hop counts twice, with no failures and no
retries.

| Cutout | Bytes | Requests | Wall time at 4 s pacing |
|---|---|---|---|
| First cutout in a file (64 KB tail, YAML, block header, 19-chunk walk, 1 chunk) | 5.7-8.9 MB (f062's YAML is 4.6 MB) | 24 | 91-95 s |
| Same with err | 9.9 MB | 45 | 175 s |
| Later cutout in the same file (table already walked) | 8.4 MB (2 chunks) | 1 | 5-23 s |
| Later cutout with err | 16.8 MB | 2 | 13-22 s |

Each full file is 505-510 MB. Four cutouts per band fetched 30.9-34.2 MB (about 6%), or 60.4 MB with err. One
later cutout costs about 1.7% of the file. The whole gate fetched 187 MB, against 2.53 GB for the five files.

## Caveats

- **The chunk walk is sequential.** Reaching row *y* needs about y / 210 small requests the first time a file is
  touched. At the 4 s pacing, a cutout near the top of the image costs about 100 s per band. Later cutouts from the
  same file reuse the walked table. The table is held in memory only and is not yet saved to disk.
- **The data is barely compressible.** Each 4 MiB chunk stores about 4.21 MB, so a cutout costs 1-2 whole chunks per
  array (4-8.5 MB). That still saves 60-120x over the full file, but it is not kilobytes.
- **err doubles the cost.** It is a separate block with its own walk and chunks.
- **Not verified for other layouts.** Only lz4 and uncompressed blocks are supported. Other layouts are refused,
  not guessed: zlib/bzp2 blocks, streamed blocks, external arrays and non-contiguous strides. The code reads the
  chunk size from each chunk header, so it does not assume 4 MiB.
- **No checksum check on partial reads.** The ASDF block MD5 covers the whole block, so ranged reads cannot check
  it. Integrity rests on TLS, the 206/Content-Range/size checks, ETag If-Match, lz4's exact-size decode and the
  sanity bounds on each chunk header.
- **Coverage of the gate.** The gate compared bits for one cell, five bands, four positions and err on one band,
  against files downloaded earlier and confirmed the same by first/last 64 KB and size. Other cells and processing
  versions are untested.
- None of the four gate positions held NaN pixels, so NaN handling was proved by the offline tests (5% NaN
  arrays), not by the live gate.
- The YAML tree differs in size by band (1.4 MB for f146, 4.6 MB for f062) and is fetched whole once per file.
  This is the largest fixed overhead after the chunks.
- `asdf._compression.Lz4Compressor` is a private asdf API. If it moves, a fallback does the same framing with
  `lz4.block` directly.
