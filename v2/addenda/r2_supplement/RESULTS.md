# r2 supplement: results (13 Dec 2026), instructed by Ops

**NOT A DETECTION CLAIM.** v2.2 is an ensemble feature after D8. This is a completeness fix, not a selected rescoring: every v1 flag in the 18 cells r2 left out has an output record, whatever its value.

Predeclaration: `PREDECLARATION.md`, commit a6e09595, sha256 `655ba2f1…b6959a`, re-hashed before the start and found to match. The lead's memory decision (option A) is in that file.

**Reviews (13 Dec 2026):** Claude reviewer + Codex gpt-6.2-astra xhigh (dispatched by Ops). Both returned ACCEPT WITH CHANGES on commit f1a4f717 and agree on every score and count. Where they differed, the stricter finding has been applied below. Review files: `REVIEW_CLAUDE.md` and `REVIEW_CODEX.md` in this folder (copies of `<WORKDIR>\addenda\review_r2_supplement\REVIEW.md`, sha256 `75834115…e5d3`, and `…\review_r2_supplement_codex\REVIEW.md`, sha256 `7f7ca05f…4d9b`).

## Headline

- **All 118 omitted v1 flags have output records.** Of these, 115 have a numerical stage-1 score, two reached the coadd edge (x61y61_179, x61y65_270: status `edge`, null score, placed in the empirical group by PSF metadata, as r2's edge records are) and one NPZ lacked a stack plane (x63y56_118). Coverage counts all 118 records.
  - Every cell took the route the predeclaration predicted: 9 cells empirical (60 flags), 9 cells fallback (58 flags).
- **Canonical v1 flag-ID coverage, 651/651: PASS** on r2 + supplement.
  - 106/106 cells with v1 flags; 651/651 canonical flag IDs; no duplicate or unexpected IDs; all 651 records within 0.1″ of their canonical host (hardened checker, below).
  - No exclusions file was used.
  - r2 alone still FAILs: 88/106 cells, 533/651 flags.
  - This is ID coverage. It does not establish that every record carries a score: 10 of the 651 source records have null stage-1 scores.
- **Known lens in the list: the previously studied development control.** The supplement newly includes the previously studied development control `054m53x63y64_212`. Its position matches ECLIPSE grade-A `EUCL-DR1-L003345` at 0.047″ (0.046592″ recomputed). Its gated median ΔBIC is 921, below 5000. It is listed separately from candidates and provides no independent held-out recall measurement. It served as a training-cell development control in x63y64 (VALIDATION.md:13), was already scored by v2 and recovered by v1, and failed the frozen D8 control test at all nine offsets (PREDECLARATION_v2.md:90, 112–113, 232–235). VizieR catalogue coverage remains UNVERIFIED.
- **2 supplement records reach D8's T = 5000** (report only, not detections):
  - x63y58_66: θE 0.28″, colour FAIL, NPZ + cached route;
  - x61y61_237: θE 0.47″, colour NOT_TESTABLE.
  - Both are far below the ~0.9″ confirmability floor, so neither is a credible candidate as it stands. All 4 merged empirical records at ≥ 5000 have θE ≤ 0.57″. No fallback record reaches it.
- **Training and held-out cells.** 6 of the 18 cells are v2's own split (VALIDATION.md): training x60y62 and x63y64; held-out x63y58, x62y57, x61y61 and x61y59. Records from the training cells are not held-out. Whether any D7/D8 choice used held-out flags from these cells is UNVERIFIED here.
- Before/after hash check: 48 files, 0 differences. The r2 files were not written.

**How to read the tables below.** Ranks order model features within each PSF class. Both supplement entries with gated median ΔBIC ≥ 5000 lie below the approximate 0.9″ confirmability floor. Empirical #1 has θE 0.280″ and fails colour. Empirical #3 has θE 0.475″ and untestable colour. Fallback #5 has θE 0.508″ and fails the tangential test, so its stage-1 ΔBIC of 6875 has no ensemble median. "Gated" means more than a positive stage-1 ΔBIC: the gate requires an eligible, unscreened fit, positive score, multiple imaging and a tangential result other than FAIL (`ranked_v22.py:242–245`, `v2core.py:1203–1209`); 24 supplement records with positive stage-1 scores were not gated.

**Ordering.** Candidate ranks are separate by PSF class and reproduce frozen r2 ordering, including its bottom placement of the screened zero-score record (r2's x60y55_16 sits at merged fallback rank 525; the frozen ranker maps an ungated stage-1 value of zero to −1e30, `ranked_v22.py:159–165`). The two recovered catalogue matches share a separate appendix.

## Supplement list (`v2/results/ranked_v22_r2_supplement_20261213.{json,jsonl,md}`)

| Class | Records | Cells | Gated | Gated median ≥ 5000 |
|---|---|---|---|---|
| Empirical cell PSF | 59, of which 2 `edge` (+1 recovered known lens) | 9 | 33 | 2 |
| PSF-fallback (indicative only) | 57 | 9 | 30 | 0 |
| Not scored (NPZ has no stack plane) | 1 (054m53x63y56_118) | 1 | 0 | 0 |

## Merged view (`..._merged_view.{json,md}`): "r2 + supplement (merged view)"

- **Source records:** 651 (533 from r2, 118 from the supplement).
- **Unique objects:** 634 under the same-object rule (≤ 1.0″, |Δmag| < 0.75).
- **Same-object pairs:** 17. 11 are r2's own pairs; 6 involve a supplement record.

| Class | Records (r2 + sup) | Unique objects | Gated | Gated median ≥ 5000 |
|---|---|---|---|---|
| Empirical | 112 (53 + 59) | 112 | 63 | 4 (2 r2 + 2 sup) |
| Fallback | 533 (476 + 57) | 525 | 346 | 22 (all r2) |
| Not scored | 4 (3 + 1) | 4 | 0 | 0 |

Recovered known lenses in the merged view: L011565 (r2) and L003345 (supplement; v2's development control, not new recall).

The merged view's not-scored class keeps r2's x56y66_128 and x60y55_226 as r2 has them. Both were scored on 13 Dec as dated addendum rows (edge-coverage CLOSEOUT §2; neither gated). They are outside this view's predeclared inputs.

### New supplement entries in the merged top 20

**Empirical (8 of the top 20):**

| Merged rank | Host | Median ΔBIC | Stage-1 ΔBIC | θE (″) | Counter LLR | Colour | Tangential |
|---|---|---|---|---|---|---|---|
| 1 | 054m53x63y58_66 | 9094 | 7860 | 0.28 | 12247 | FAIL | PASS |
| 3 | 054m53x61y61_237 | 5743 | 5092 | 0.47 | 0 | NOT_TESTABLE | PASS |
| 6 | 054m53x61y59_277 | 4915 | 4866 | 0.97 | 0 | NOT_TESTABLE | PASS |
| 8 | 054m53x62y63_217 | 4593 | 4593 | 0.48 | 0 | NOT_TESTABLE | PASS |
| 10 | 054m53x62y63_152 | 4481 | 4481 | 0.73 | 0 | NOT_TESTABLE | PASS |
| 12 | 054m53x61y59_221 | 4013 | 6284 | 0.57 | 0 | NOT_TESTABLE | PASS |
| 16 | 054m53x61y59_254 | 3190 | 1772 | 0.53 | 1981 | FAIL | PASS |
| 19 | 054m53x61y59_238 | 2901 | 363 | 0.50 | 0 | NOT_TESTABLE | PASS |

- **Scoring route.** Twelve supplement records used NPZ cutouts with the cached empirical cell PSF. Five enter the empirical top 20 at ranks 1, 6, 12, 16 and 19. Their error planes were estimated from the cutouts (outer-pixel scatter); the full-coadd route reads the measured per-pixel error plane (`rescore.py:40–70`, `cell.py:73`). Score equivalence to the full-coadd route is UNVERIFIED. The other 3 (ranks 3, 8 and 10) were scored from the full coadds, as r2's empirical records were. The route was predeclared (PREDECLARATION §1); no r2 record used it. The merged-view md now carries a route column.
- **Route comparability.** No host has been scored both ways. The route's 12 records rank higher than the coadd-route records (5 of 12 in the merged top 20, against 3 of 47), which the small numbers cannot separate from a route effect. Merged #1 is on this route. A paired check (one or two coadd-cell hosts scored through the NPZ + cached route) would need its own predeclaration before any of these 5 rows is used.
- **#1 is not credible as it stands.** 054m53x63y58_66 has θE 0.28″, far below the ~0.9″ confirmability floor, and its colour test FAILs.
- **θE across the 8.** Only 054m53x61y59_277 (θE 0.97″) is above that floor.

**Fallback (1 of the top 20):**

| Merged rank | Host | Median ΔBIC | Stage-1 ΔBIC | θE (″) | Counter LLR | Colour | Tangential |
|---|---|---|---|---|---|---|---|
| 5 | 054m53x63y56_161 | – (not gated) | 6875 | 0.51 | 36844 | PASS | FAIL |

It is **not gated**: its stage-1 ΔBIC is positive (6875), but its stage-1 tangential test FAILs, and the D7 gate requires tangential not FAIL. θE 0.51″ is below the ~0.9″ floor. Under r2's key it ranks on its stage-1 ΔBIC, as r2's own non-gated rows do (for example r2 empirical #14). A tangential-FAIL host at #5 is not a candidate.

### Same-object pairs involving the supplement (6)

| r2 or supplement record A | r2 or supplement record B | Outcome |
|---|---|---|
| 054m53x61y62_131 (r2, fallback) | 054m53x62y62_98 (sup, fallback) | sup record dropped (smallest cand_id kept) |
| 054m53x61y64_327 (r2, fallback) | 054m53x61y65_270 (sup, empirical, `edge`) | different classes; both kept |
| 054m53x64y64_79 (r2, fallback, merged rank 30; source rank 28) | 054m53x63y64_103 (sup, empirical, merged rank 29; source rank 14) | different classes; both kept |
| 054m53x63y65_97 (r2, not scored) | 054m53x62y65_133 (sup, fallback) | **this object now has a v2.2 score**: not gated, stage-1 ΔBIC −65 |
| 054m53x61y61_179 (sup, empirical, `edge`) | 054m53x62y61_207 (sup, fallback) | different classes; scored via fallback only: gated, median 438 |
| 054m53x63y56_118 (sup, not scored) | 054m53x63y57_149 (sup, empirical) | scored via x63y57: not gated, stage-1 ΔBIC −3997 |

**F1 follow-up.** The review's "no v2.2 score anywhere" object (x63y65_97 / x62y65_133) is now scored: not gated.

## Coverage (`v2/coverage_assert.py`)

**Canonical v1 flag-ID coverage, 651/651. r2 + supplement: exit 0, PASS** (hardened checker, run with `--expect-flag-cells 106 --expect-flags 651`).

| Measure | Result |
|---|---|
| Inventory cells | 118 (guarded): 114 scratch JSON, 4 Apple M2 Max Mac batch 3 |
| Cells with 0 v1 flags | 12 |
| Cells with v1 flags present | 106/106 |
| Canonical v1 flag IDs present | 651/651 |
| Ranked records / distinct ids / duplicates / unexpected ids | 651 / 651 / 0 / 0 |
| Position check (≤ 0.1″ from canonical host) | 651 checked, 0 mismatched |

r2 alone: exit 1, 88/106 cells, 533/651 flags (as in the predeclaration).

**Checker hardening (13 Dec, review fixes Claude S9 / Codex S6).** Both reviewers found that the checker could pass vacuously: an empty inventory gave exit 0 at 0/0, and a batch cell with no `hosts` defaulted to an empty list. `coverage_assert.py` now:
- exits 2 unless the inventory yields `--expect-cells` cells (default 118);
- exits 2 on malformed host lists or labels;
- FAILs on a denominator mismatch (`--expect-flag-cells`, `--expect-flags`), on duplicate or unexpected ids, and on a ranked record more than 0.1″ from its canonical host.

Tested on 13 Dec:

| Case | Result |
|---|---|
| r2 + supplement | PASS, exit 0 |
| r2 alone | FAIL, exit 1 |
| Empty inventory | exit 2 |
| Duplicated id | FAIL |
| Record moved by 2.2″ | FAIL |
| `--expect-flags 650` | FAIL |

It still establishes ID coverage, not score availability.

## Run record and deviations

**Lanes:**

| Lane | Cells | Flags | Window (UTC) | Peak working set |
|---|---|---|---|---|
| 1a | 7 coadd cells | 48 | 03:09:52 → stopped 03:13:00; resumed 03:36:20 → 04:46:36 | 3.64 GB (process peak); 3.36 GB sampled |
| 1b | x62y64 | 14 | 03:21:23 → 03:36:19 | 0.22 GB |
| 2 | 10 cells (7 + 3) | 41 + 15 | 03:09:52 → 04:42:56 | 0.24 GB |

- **Totals.** Summed host time 2.97 h, mean 91 s per host. Minimum sampled free RAM was 9.45 GiB (`mem_lane2.jsonl`). Sampling is every two seconds, so this is not a continuous minimum.
- **Lane 1b cap.** Lane 1b also had a configured cap of 3 GiB against its predeclared 1 GiB allowance (`lane1b.json`). Its peak was 0.220 GiB. No scoring parameter changed.
- **Priority.** Below-normal scoring priority was verified by interpreter self-readback (0x4000), recorded for all four scoring interpreters, with isolated Python and all three thread settings at 1. The archived Get-Process check (`launch.log`) shows only the normal-priority launcher stubs; a second, external priority check on the actual interpreter PIDs is UNVERIFIED. The venv `python.exe` processes Get-Process lists are redirector stubs at Normal priority. Each one only waits for its interpreter, which is a child process.
- **Threads and disk.** Threads were 1 (OPENBLAS/OMP/MKL). C: free space was 25.8 GB at the start and 25.0 GB later.
- B1 T4 (PID 1652) ended on its own during the run. The Apple M2 Max Mac was not used.

**Deviations, dated 13 Dec 2026:**

1. **Launcher bug before any scoring.** At 03:09:32Z the first launch failed inside `run_frozen.py` before anything was scored. A ctypes argument-type bug in `SetPriorityClass` (pseudo-handle overflow) caused it, and no shard was written. I declared the Win32 argument types and relaunched at 03:09:52Z. The scoring path is untouched. The attempt-1 logs are kept.
2. **Lane 1a memory cap.** Lane 1a stopped at 03:13:00Z on the predeclared 3 GB cap (3.12 GB sampled; the watchdog exits before `invocation_end`, so that attempt's process peak was not logged). The lead raised the cap to 5 GB at about 03:20Z, by message to the worker: "Decision: A2. Raise lane 1a's cap to 5 GB, keep the 4 GB free-RAM floor, and resume with the identical command… At most 2 compute processes still applies… Record this in RESULTS.md as a dated operational deviation." The predeclared peak estimate of 2.0–2.5 GB (UNVERIFIED) was about 50% low against the measured 3.64 GB; future coadd-route caps should allow for that. Scoring code, inputs and route were unchanged. 1a resumed with the identical command after 1b finished, which kept at most 2 compute processes; it skipped the 1 key already scored. Lane 1b was run as its own process while 1a was stopped, with the same predeclared arguments.
3. **Rank step run in the foreground.** `ranked_v22.py rank` and the merged-view build each took seconds. They ran in the foreground under `python -I` through an inline `runpy` wrapper with thread variables set to 1, at normal priority, not through `run_frozen.py`. No scoring is involved. The exact command lines for the rank, finalise and merge steps were not recorded; the independent review reproduced the rank JSON exactly from the shards, so there is no impact on the result.

**Integrity checks:**
- `hashcheck.py` was run before and after. It covers the frozen code, the 18 search JSONs, the 9 ctx caches, the 4 r2 files, known-lenses and the inventory: 48 files, 0 differences.
- Known-lens catalogue status is as in r2: ECLIPSE and SIMBAD ok; VizieR UNVERIFIED (404).

## Files

- **Repo:**
  - `v2/results/ranked_v22_r2_supplement_20261213.json` (`0d1d14f1…2ea5`)
  - `.jsonl` (`c1ae47a9…ebba`)
  - `.md` (`f2eb2285…b427`)
  - `_merged_view.json` (`2c59208d…75c2`)
  - `_merged_view.md` (`06717dd7…6a52` after the review fixes added the route column and reading notes; was `af0b2072…2702`; the merged-view JSON is byte-identical after regeneration)
  - `v2/coverage_assert.py` (hardened after review; was `e73ee72a…e6a5` at the run)
  - this folder's `run_frozen.py` (`494a8ce4…30f1`), `hashcheck.py`, `finalise_supplement.py`, `merge_view.py`
- **Data:** `<WORKDIR>\addenda\r2_supplement\`. It holds 37 files: shards, lane specs, launch, lane and memory logs, coverage reports, hash records. Its `SHA256SUMS` sha256 is `2c44e4b1…c0bd`.
