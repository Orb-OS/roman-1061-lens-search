# r2 supplement: v2.2 scoring of the 118 v1 flags left out of r2, predeclaration (13 Dec 2026), instructed by Ops

Written **before** any scoring and before any review-NPZ or coadd pixel is read. The lens lead commits it; the worker that wrote it does not commit. Phase B starts only after the lead says this file is committed.

**Why.** The frozen r2 v2.2 ranked list (`v2/results/ranked_v22_r2*`, 533 records from 88 cells) was built from the inputs it was given. 118 v1 flags in 18 searched cells were never given to `ranked_v22.py score`. This is an input omission (edge-coverage closeout review, finding F1; `<WORKDIR>\addenda\review_edge_closeout\REVIEW.md`, `r5.log`, `r6_origins.py`).

**Selection statement.** This is a completeness fix, not a selected rescoring. The 18 cells are chosen only because r2 has no record from them. Every v1 flag in them is scored, whatever its v1 or v2.2 value. No flag is added, dropped or re-scored for any score-based reason. Nothing here is a detection claim: v2.2 is an ensemble feature after D8.

## 1. Inputs

All paths are under scratch `S = <HOME>\AppData\Local\Temp\claude\s\034032520600\scratchpad\`. Every cell name carries the `054m53` prefix.

The flags were re-derived from each cell's canonical v1 search JSON: hosts with `passes_v1` true. That is the rule `ranked_v22.py` uses to feed the scorer (`rescore.flagged`). For all 18 cells, the count with `passes_v1` and `status == "ok"` is the same. Each flag's 167 px review NPZ exists at `<dir>\review\<cell>\<cell>_<label>.npz`: 118 of 118 were checked by path only, not opened.

Two facts were read from disk without opening any pixel. Coadds: all five `*_<cell>_*_coadd.asdf` files are in `S\data`. Cell context cache: `S\v2work\ctx_<cell>.json` and `.npz` exist.

| Cell | Directory | v1 flags | Coadds in `S\data` | ctx cache | Expected route (by the frozen code's own rule) | Search JSON sha256 |
|---|---|---|---|---|---|---|
| x60y62 | search_v1 | 1 | yes | yes | coadds, cell empirical PSF | `68ff1558a50cc974bdc6a814a26d06d11a3355d97062b2e999e243c3bbf59a35` |
| x61y59 | search_v1 | 6 | no | yes | NPZ + cached cell empirical PSF | `0097b59d6e12f61f8342658b930a66fb04e1a55568e61d702530a9e34334a850` |
| x61y61 | search_v1 | 8 | yes | yes | coadds, cell empirical PSF | `5eba605ced97260389b9adce3c7704e0cb30819a164a3364b47f0c96d68d02fc` |
| x61y65 | search_v1 | 7 | yes | yes | coadds, cell empirical PSF | `72b7fdd99cc2e4da369582513043f1ba44d00ede6eacf62ced58795805711939` |
| x62y57 | search_v1 | 8 | yes | yes | coadds, cell empirical PSF | `6e5286f081236f403fbf29bf998787953f6b55c26d19d0aed816e0bd3a952f00` |
| x62y61 | search_v1 | 6 | no | no | NPZ, PSF-fallback | `feb57a0340a543d0ad805719868f1747b7ecafe6ebb42e6727a05ac3d09400a3` |
| x62y62 | search_v1 | 7 | no | no | NPZ, PSF-fallback | `940881a03a530f0a8ab2e7c53217fa643ab59611d743f4052104828716fe8bc1` |
| x62y63 | search_v1 | 10 | yes | yes | coadds, cell empirical PSF | `7d8cebe0c7d5d47096c01355bce41a4ef85c8caa10f3a08bd7d11f0704fb4b4d` |
| x63y57 | search_v1 | 9 | yes | yes | coadds, cell empirical PSF | `1b9ab1abbaa36d5b6e68934d87d8a0008603e6d65cd910e25ca4c3dfa07e453c` |
| x63y58 | search_v1 | 6 | no | yes | NPZ + cached cell empirical PSF | `eadcaa15858a6713f5a283ab5cb932ce7acddd5363a9e9832fda1f0051c2ecb4` |
| x63y59 | search_v1 | 4 | no | no | NPZ, PSF-fallback | `8350a605ec732454ac01290a3d104ae595223ff394dc27e6866f8cdfd66a04d9` |
| x63y60 | search_v1 | 7 | no | no | NPZ, PSF-fallback | `824141aeb1416d6a415c57ad06d28244d95002e779e30aabbee896c1bbf6f364` |
| x63y62 | search_v1 | 5 | no | no | NPZ, PSF-fallback | `1d4744abc59f861af46b631299cf694f7882900c29178a50cf49b8884cab8e57` |
| x63y64 | search_v1 | 5 | yes | yes | coadds, cell empirical PSF | `d4ecd06172097d9340447ace7ffea91832737a3e5d7b6dddd4cceab01d9f6ff4` |
| x60y64 | search_mac3_refused | 2 | no | no | NPZ, PSF-fallback | `b0fd697c44132653c30a2b9efd03491cea8ddae83c52a0c3b2b85224da195552` |
| x62y64 | search_mac3_refused | 14 | no | no | NPZ, PSF-fallback | `7649f49f521e3344d40adf673db698b17d2b59e17afe8fca46b58be4cd49e277` |
| x62y65 | search_mac3_refused | 6 | no | no | NPZ, PSF-fallback | `e1d6cc3b7ad866029e582c3ff025d42c334726fc8caaf2555ac97ee2a891dd2f` |
| x63y56 | search_mac3_refused | 7 | no | no | NPZ, PSF-fallback | `61557b28a6f47cc2a2b78a5de9d32a854c8baa5d3410120ec5c59501c5bf85a0` |
| **18 cells** | 14 + 4 | **118** (89 + 29) | 7 | 9 | 60 flags in 9 cells empirical, 58 flags in 9 cells fallback (expected) | |

- **Canonical JSON check.** Each of these 18 JSONs is the one `coverage_assert.py` picks as canonical: the r5 preference rule, made deterministic. `search_v1` and `search_mac3_refused` hold exactly these 14 and 4 JSONs, with no stubs.
- **Cache check.** None of the 9 ctx caches has a Gaussian band in `psf_info`, so `build_ranking` will not relabel them to fallback.
- **The NPZ + cached-PSF route is not exercised by r2.** x61y59 and x63y58 (12 flags) take that branch of `FallbackNpzContext`, labelled "cell empirical PSF (cached)". No r2 record took it: r2's 53 empirical records all came from coadds. This is the frozen code's own rule, not a choice made here. It is stated so the reader knows these 12 records are NPZ-scored with an empirical PSF.
- **The class column is a prediction.** The actual class comes from the code at run time. A difference is reported, not corrected.

## 2. Route (frozen; no tuning, no change to the scoring path)

**Code.** Code is used as committed at HEAD `3dff87aa` (working tree clean for these files):

| File | Git blob id |
|---|---|
| `v2/ranked_v22.py` | `df0f8d9c` |
| `v2/v2core.py` | `80d0cf64` (VERSION v2.2, `T_GATE = 0.0`) |
| `v2/rescore.py` | `e65aae2e` |
| `cell.py` | `7f8db8bc` |
| `field_controls.py` | `5ca3d93a` |
| `recid.py` | `e859f348` |
| `inventory/known-lenses.json` | `9b358353` |

- **Change since r2.** r2 was built at `d67ff2b4`. The only change to `ranked_v22.py` since then is `3dff87aa`: the on-disk id field is written as `cand_id`, not `key`. `recid.py` was added in that same commit. The other five files are unchanged since `d67ff2b4` (`git diff --stat` is empty).
- **Working-copy sha256.** These are checked before and after the run:

| File | Working-copy sha256 |
|---|---|
| `ranked_v22.py` | `103dc494295377337b0be4a892f3df4802fd1549f50b303ef5ef2de90ce380ba` |
| `v2core.py` | `6c89e6b134decb4273fe82c79af2722fb601a6167c99e07cde01b4f4b95a37e9` |
| `rescore.py` | `0dd3bb2329c387b89e17818533d52a28c3d901b68517b88cdf3dab83490e51eb` |
| `cell.py` | `7c2856e217dd20972170c2115ae661a328710d4f23efab78e478682d7e43d85c` |
| `field_controls.py` | `74838d0f815dc6978ba784c3f3b59f116b4361e691706c1c4867d805488872a9` |
| `recid.py` | `98afda812b1d1f4fd2a51151424b5f69cd6e97f2dacd73c34bb31c5e7737baf0` |
| `known-lenses.json` | `6ce122d325c2c98966a4d5be4321fc2894248c8e60c41fa5b21da3eb52604e1a` |

- **ctx caches.** The sha256 of the 9 ctx caches (`.json` and `.npz`) is recorded before the run and checked after. Read-only use is expected, since every cache already exists.

**Arguments, as r2.** r2's score runs (`S\v2work\run_topup.sh`, `run_aism73.sh`) used:
- `--data S\data S\data_mac1 S\data_mac2`
- `--cache S\v2work`
- `--cells` for sharding
- `OPENBLAS_NUM_THREADS = OMP_NUM_THREADS = MKL_NUM_THREADS = 1`

The supplement uses the same `--data` and `--cache`. Only `--search` and `--cells` differ, and those name the inputs above. Four `score` invocations run in two lanes. Each lane runs its invocations one after the other:

| Lane | Invocation | `--search` | `--cells` | Flags |
|---|---|---|---|---|
| 1 | a | `S\search_v1` | x60y62 x61y61 x61y65 x62y57 x62y63 x63y57 x63y64 (the 7 coadd cells) | 48 |
| 1 | b | `S\search_mac3_refused` | x62y64 | 14 |
| 2 | a | `S\search_v1` | x61y59 x62y61 x62y62 x63y58 x63y59 x63y60 x63y62 | 41 |
| 2 | b | `S\search_mac3_refused` | x60y64 x62y65 x63y56 | 15 |

- **Output.** Each invocation writes its own shard, `S\r2sup\shards\sup_<lane><a|b>.jsonl`.
- **Scoring path.** This is `ranked_v22.score` unchanged:
  - stage 1 is one v2.1 fit;
  - the D7 5-jitter ensemble runs only if stage 1 is gated at `T_GATE = 0`;
  - the PSF class comes from coadd/ctx-cache availability, as in the table;
  - an NPZ with no stack plane gives an `npz_incomplete` record, scored as `not_scored`, as in r2.
- **Python `-I` and a launcher.** Under `-I`, Python 3.12 does not put the script's directory on `sys.path`, so `ranked_v22.py` cannot import `rescore`. Each invocation therefore runs through `addenda/r2_supplement/run_frozen.py`, a launcher that does five things:
  1. sets the three thread variables to 1 before numpy is imported;
  2. sets its own process to BELOW_NORMAL priority and reads it back, stopping if the read-back is not BELOW_NORMAL;
  3. puts `v2/` first on `sys.path`;
  4. runs `ranked_v22.py` with `runpy.run_path(..., run_name="__main__")` and the arguments above;
  5. on exit, logs the peak working set.

  It adds nothing to the scoring path. Its sha256 goes in RESULTS.md.
- **Ranking the supplement.** `ranked_v22.py rank <4 shards> --md ... --json ... --cache S\v2work`, as r2 was ranked with `--cache S\v2work`.

## 3. Output

**Files.** These are new files only; r2 is untouched:

| File | Content |
|---|---|
| `v2/results/ranked_v22_r2_supplement_20261213.json` | the `rank` report: groups `empirical` / `fallback` / `not_scored`, recovered known lenses, known-lens controls, no-position; field `cand_id` |
| `v2/results/ranked_v22_r2_supplement_20261213.md` | the `rank` tables, written by the same call |
| `v2/results/ranked_v22_r2_supplement_20261213.jsonl` | one record per supplement flag, built as r2's merged JSONL was (the logic of `S\v2work\finalise_ranked2.py`), written through `recid.to_disk` |

- **JSONL fields.** These are the same as r2's merged JSONL, with `cand_id` in place of `key`:
  - the full score record;
  - `field_type`;
  - `psf_group`: empirical PSF / PSF-fallback / not scored;
  - `psf_kind`;
  - `group_rank`: the rank within the supplement's own PSF group.
- **The r2 files are not edited, re-ranked or rewritten:** `ranked_v22_r2.json`, `.md`, `_merged.jsonl` and `_summary.md`. Their sha256 is checked before and after.

## 4. Merged view: "r2 + supplement (merged view)"

This is built afterwards from `ranked_v22_r2_merged.jsonl` (533 records) and the supplement JSONL (118 records). It goes to `v2/results/ranked_v22_r2_supplement_20261213_merged_view.{json,md}`. Every heading and file carries the label **"r2 + supplement (merged view)"**. It is a view: it replaces neither r2 nor the supplement list.

- **Classes.** Empirical and fallback stay separate classes and are never merged.
  - Within each class, rows are ranked by r2's key: the D7 ensemble median ΔBIC for gated hosts, else the stage-1 ΔBIC. This is `ranked_v22.build_ranking`, called unchanged on the combined records with `cache = S\v2work`, including `field_controls.split_field`.
  - Recovered known lenses, known-lens controls, no-position and not-scored records stay in their own sections.
- **Cross-cell de-duplication.** The rule is as in EDGE_COVERAGE and `t3_r2_dups.py`. Two records are the same object if both hold:
  - on-sky separation ≤ 1.0″ (tangent plane at Dec −52.8°);
  - |Δ F146 kron mag| < 0.75. If either magnitude is missing, the separation alone decides.

  Objects are the connected components of the pair graph over all 651 records.
- **Which record is kept.** Within one class, one record per object is kept. The rule never uses the score:
  - (1) a scored record (stage-1 score not null and status not `edge`/`npz_incomplete`) is kept over an unscored one;
  - (2) after that, the record with the lexicographically smallest `cand_id` is kept.
- **Same object in both classes.** One record is kept in each class, both are listed as a cross-class pair, and the object is counted once in the all-class unique count.
- **What the merged view reports.** Every pair (kept or dropped, class, sep, Δmag), and a recount of unique objects per class and overall.
- **Merged rank.** Each row also carries its r2 rank or supplement rank, so nothing in r2 changes.

## 5. Reporting (RESULTS.md, phase B)

**Supplement**, per class (empirical / fallback / not scored):
- record count;
- gated count;
- the count with a gated D7 median ΔBIC ≥ 5000, the D8 frozen T. This is report-only, not a detection;
- recovered known lenses and controls, if any.

**Merged view**, per class:
- records, then unique objects after de-duplication;
- gated, and ≥ 5000;
- the supplement entries that enter the merged top 20, with host, merged rank, median ΔBIC (or stage-1 ΔBIC when not gated) and θE.

**Also reported:**
- the predicted vs actual route per cell;
- timings and the peak working set per lane;
- the coverage result (section 6);
- every deviation.

## 6. Coverage assertion (process fix): `v2/coverage_assert.py`

**What it does.** The script reads JSON only, with no pixels and no network. For each of the 118 cells in the pinned inventory (`inventory/1061-skycell-products.json`), it takes the canonical v1 search record:
- the scratch search JSON by the review's r5 preference rule, made deterministic;
- else the first `--batch` Apple M2 Max Mac batch JSON that holds the cell.

It then counts the v1 flags (`passes_v1`). For every cell with v1 flags, it checks that the cell, and each of its flags, is in the given ranked output(s), or that the cell is named with a non-empty reason in an `--exclusions` JSON. It exits 1 otherwise, and 2 on bad input. It prints:
- cells with v1 flags present/total;
- flags present/total;
- the Apple M2 Max Mac-batch-only cells;
- any ranked record that does not match a canonical flag.

**The inventory accounting, exact:**
- 118 inventory cells: 114 have a scratch search JSON. 4 have none: x60y67, x61y54, x62y59 and x62y68. Those 4 were searched in Apple M2 Max Mac v1 batch 3, and their canonical record is `<HOME>\Documents\GitHub\orb-skills-wt-mac-register-roman\.agent-runs\lens-batch3\out\batch.json` (sha256 `754304651b493517cb4f35856da514f4a55a0d251872c01828a795e2e9322c87`).
- 12 of the 118 cells have **0** v1 flags. 11 are scratch cells: x56y63, x57y64, x58y54, x58y59, x63y67, x64y66, x65y64, x66y57, x66y58, x66y59, x66y60. 1 is a batch-3 cell: x62y68. They need no ranked record.
- That leaves **106 cells with v1 flags, holding 651 flags**:
  - 103 scratch cells with 640 flags (the review's "640 flags in 114 cells" counts the 11 zero-flag scratch cells in its 114);
  - 3 batch-3 cells: x60y67 (3), x61y54 (2), x62y59 (6), 11 flags in all. All 11 are already in r2, from `lens-batch3/out/batch.json`.
- **Correction to the brief.** The brief expected "114/114 cells with v1 flags". The correct figures are **106/106 cells with v1 flags and 651/651 flags**. 114 is the number of cells with a scratch search JSON, not the number with v1 flags.
- So "118/118 inventory cells" means:
  - every inventory cell has a v1 search record: 114 scratch plus 4 Apple M2 Max Mac batch 3;
  - of these, 106 have v1 flags, and every one of those must be in a ranked output;
  - 12 have none.

**Result on r2 alone (run 13 Dec 2026, before any scoring).** The command was:

`python -I v2/coverage_assert.py --scratch S --batch <lens-batch1..4 batch.json> --ranked v2/results/ranked_v22_r2_merged.jsonl`

It returned exit 1, **FAIL**. The same result comes from `ranked_v22_r2.json` with `--batch` batch 3 only.
- Inventory cells 118: scratch JSON 114, Apple M2 Max Mac batch JSON 4, none 0. Cells with 0 v1 flags: 12.
- Cells with v1 flags present: **88/106**. v1 flags present: **533/651**.
- Records not matching a canonical flag: 0.
- Cells with v1 flags and no ranked record (18 cells, 118 flags): x60y62 (1), x60y64 (2), x61y59 (6), x61y61 (8), x61y65 (7), x62y57 (8), x62y61 (6), x62y62 (7), x62y63 (10), x62y64 (14), x62y65 (6), x63y56 (7), x63y57 (9), x63y58 (6), x63y59 (4), x63y60 (7), x63y62 (5), x63y64 (5). These are exactly the 18 cells of F1.

**Expected on r2 + supplement (both files given to `--ranked`):** PASS, 106/106 cells and 651/651 flags, with no exclusions file. Any other result is reported as it stands, not hidden by an exclusion added after the run.

## 7. What makes the run invalid (reported as INVALID, not patched)

- Any sha256 differs between the before and after checks: the frozen code, the 18 search JSONs, the 9 ctx caches, the r2 files or the known-lens file.
- Any code, threshold, argument or route differs from section 2. That includes running a flag outside the 18 cells, or running any flag twice with different settings.
- The flags fed differ from 118, or from the per-cell counts above (the score log's "N flags" line).
- Any r2 file is written.

**Not invalid, but reported as they are:**
- **Resume.** If a lane stops (reboot, crash), it may be resumed only with the identical command, which skips keys already scored (`ranked_v22`'s own resume). It is logged as a deviation.
- **Host failures.** A host that raises a traceback, or whose NPZ is missing (`skipped: NPZ not present`), is not retried with other settings. It appears in RESULTS.md as unscored with its error, and coverage_assert will then FAIL on it. An `npz_incomplete` record counts as present: it is a ranked record in `not_scored`, as in r2.

## 8. Resource limits

- Windows laptop only: no network, no Apple M2 Max Mac, no installs.
- Python is `S\venv\Scripts\python.exe` with `-I` (through the launcher), one thread (the three variables above).
- **Below-normal priority**, set by the launcher and verified two ways: its own read-back, and Get-Process PriorityClass.
- At most **2 processes**: the two lanes.
- C: free space must be **≥ 22 GB**, checked before starting; if it is below, the run does not start. At writing it was 26.0 GB.
- Outputs are small: about 2.5 MB of JSONL.
- B1 T4 (PID 1652) and the Apple M2 Max Mac CNN are not touched.
- **Memory: the 1 GB cap cannot hold for lane 1a as r2's route runs it.** The coadd route (`V.CellContext` → `cell.Cell`) loads, for each band, the 5000 × 5000 `data` and `err` planes as float32. That is about 1.0 GB for 5 bands. The inverse-variance stack then adds float64 temporaries (about 0.8 GB) and the float32 stack and stack-err planes (0.2 GB). The estimated peak is about **2.0–2.5 GB** (UNVERIFIED: estimated from the array shape in the ASDF header, not measured). Lane 2 and lane 1b (NPZ route only) are expected well under 1 GB. **Phase B needs the lead to choose one of:**
  - **(A)** accept a cap of ≤ 3 GB for lane 1a only. Free RAM at writing was 10.7 GB of 31.7 GB. The peak working set is measured and reported, and the lane stops if free RAM falls below 4 GB;
  - **(B)** keep the 1 GB cap and hold lane 1a. Its 7 cells (48 flags) then go in a dated exclusions file with the reason "held: r2 coadd route exceeds the 1 GB cap", and the coverage result is reported with that exclusion named. Routing those 7 cells through their NPZs instead is **not** an option here, because it would change r2's route.
- **Estimated run time.** r2's own records average 229 s per NPZ-route host and 190 s per coadd-route host (gated hosts about 310 s, ungated 40–60 s). Lane 1 holds 62 flags plus 7 coadd loads, about 3.5–4 h. Lane 2 holds 56 flags, about 3.5 h. Wall time is about **4 h, up to about 5 h** at below-normal priority beside B1 (UNVERIFIED: r2's timings were taken under different load). Ranking, the merged view and coverage_assert take minutes.

## 9. Phase B deliverables

- The scored supplement list (section 3) and the merged view (section 4).
- `coverage_assert.py` on r2 + supplement.
- `v2/addenda/r2_supplement/RESULTS.md`.
- The data copy (shards, logs, launcher log, coverage reports, before/after hash checks) under `<WORKDIR>\addenda\r2_supplement\` with `SHA256SUMS`.

## Lead decision before any scoring (13 Dec 2026, instructed by Ops)

Memory option A: the 7 full-coadd cells (x60y62, x61y61, x61y65, x62y57, x62y63, x63y57, x63y64; 48 flags) are scored by the frozen r2 route, with a memory cap of 3 GB for that lane. Peak memory is measured and logged. The run stops if free RAM falls below 4 GB (Windows laptop had 10.7 GB free of 31.7 GB at decision time). Every other limit is unchanged. The expected coverage result on r2 + supplement is 106/106 cells with v1 flags and 651/651 flags (the brief's 114/114 is corrected per section 7).

