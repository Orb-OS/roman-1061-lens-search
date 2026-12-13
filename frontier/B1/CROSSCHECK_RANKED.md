# B1 against the ranked list: diagnostic edge-case notes (13 Dec 2026), instructed by Ops

**These are not evidence for or against any lens.** B1 failed its pass tests: T2 found 0 of 249 bright arcs, and T3 ranked L011565 16th of 67. Every B1 score below is also far under B1's own frozen threshold, T = 7911. So none of these targets is "flagged by B1", and none is cleared by it.

Sources:
- B1 outputs: `<WORKDIR>\frontier\B1\`: cal_nulls.jsonl, heldout_nulls.jsonl, t3_cohort.jsonl.
- Ranked list: `v2/results/ranked_v22_r2.json`.
- Script: `b1x3.py` in the lead's scratchpad.

## What B1 scored

- **Coverage of the 7 B1 cells:** they hold 0 of the 53 empirical-PSF flags, 0 of the 476 PSF-fallback flags and 0 of the 3 not scored. (Josh's "149" referred to the 476 fallback list, per Ops on 13 Dec.)
- **Why the overlap is zero (added 13 Dec, from the edge-coverage review F1):** all 7 B1 cells are among the 18 cells whose v1 flags were left out of the r2 build by an input omission. B1 overlapping neither list reflects r2's coverage, not a lack of v1 flags in those cells. The r2 supplement (v2/addenda/r2_supplement/) scores those flags. **Re-run against the reviewed merged view: see the section at the end.** The section below this paragraph describes r2 alone and is kept as it was.
- **The 53 empirical-PSF flags, including the empirical top-20: none.** B1 ran on 7 cells (60y62, 61y61, 61y65, 62y57, 62y63, 63y57, 63y64), and the ranked list has no flags in any of them. The empirical flags sit in 57y66, 59y61, 59y63, 59y66, 60y59 and 61y55.
- **The PSF-fallback list: 66 flags,** plus the recovered known lens L011565. These are the T3 cohort: v1-flag review cutouts, 167 px, scored with a Gaussian PSF and noise from the cutout's own sky. They are comparable with each other, not with the null hosts. Ranks below are out of 67.
- **B1's 6 held-out false flags** (T1: 61y65 574, 1090, 4691; 63y64 3, 11, 16): none is in the ranked list.

## Edge cases among the 66 fallback flags

| Host | v2.2 fallback rank (of 476) | v2.2 Î”BIC | Î¸E (â€³) | B1 score | B1 cohort rank (of 67) | Note |
|---|---|---|---|---|---|---|
| 058y56_21 | 4 (top-20) | 7281 | 1.19 | 1160 | 2 | both methods high |
| 057y65_87 | 20 (top-20) | 5377 | 0.58 | 661 | 8 | both fairly high |
| 058y55_16 | 9 (top-20) | 6409 | 0.64 | 227 | 48 | v2.2 high, B1 low |
| 061y64_109 | 30 | 4602 | 1.15 | 198 | 51 | v2.2 high, B1 low; also fit-unstable across machines (Apple M2 Max Mac 5524, Windows laptop âˆ’60) |
| 056y64_78 | 40 | 4147 | 0.55 | 112 | 64 | v2.2 high, B1 low |
| 061y64_73 | 211 | 1227 | 0.99 | 1208 | 1 | B1's highest, v2.2 mid |
| 061y64_167 | 465 | âˆ’2508 | 0.49 | 703 | 6 | B1 high, v2.2 strongly against a lens model |
| 062y55_60 | 443 | âˆ’504 | 0.22 | 644 | 9 | B1 high, v2.2 against |
| L011565 (059y62_46, known lens) | recovered | â€” | 0.42 | 486 | 16 | the T3 anecdote |

(Host names are shortened from 054m53xâ€¦: for example 058y56_21 is 054m53x58y56_21.)

- **Agreement is close to none.** Spearman between B1's score and v2.2's ranking Î”BIC is 0.13 over the 66 fallback flags (p = 0.28). The two methods measure different things: a lens-model fit (v2.2), and what a lens-free galaxy model leaves unexplained (B1).
- **The disagreements are diagnostic, not discoveries.** B1-high, v2.2-low hosts (061y64_167, 062y55_60) look like structure that no lens model fits: candidate imposters or galaxy misfits. v2.2-high, B1-low hosts (058y55_16, 061y64_109, 056y64_78) are hosts where a lens model wins but little residual is left. That matches the review's finding that the forward model absorbs bright arcs (REVIEW_B1 F3). Of the top-20 hosts, only 058y56_21 scores high on both.
- **B2 can say nothing per target.** B2 estimates a field-wide lens count from all hosts together and has no per-host output. It also failed calibration: its real-field NÌ‚ is null bias, not a count.

## Re-run against the merged view (r2 + supplement), 13 Dec 2026

The source is `v2/results/ranked_v22_r2_supplement_20261213_merged_view.json` (sha256 2c59208dâ€¦75c2). It was reviewed by the Claude reviewer and by Codex gpt-6.2-astra at xhigh, dispatched by Ops. The script is `frontier/B1/b1x4.py` (run as `python -I b1x4.py <experiment root>` in the project venv); it is read-only, ran on 1 thread, and is diagnostic only.

The first paragraph still holds. Every B1 score is far below B1's frozen threshold T = 7911, and B1 failed T2 and T3. Nothing here is flagged by B1, and nothing is cleared by it.

### A. The 7 B1 cells are now in the list

**What the merged view holds in the 7 cells:**
- 47 of the 112 empirical-PSF objects.
- 0 fallback objects and 0 unscored objects.
- 1 recovered catalogue match: L003345 = 63y64_212, v2's development control.

**Per cell:** 60y62 1, 61y61 8, 61y65 7, 62y57 8, 62y63 10, 63y57 9, 63y64 5.

**Empirical top 20:** 3 rows sit in B1 cells:
- #3 61y61_237;
- #8 62y63_217;
- #10 62y63_152.

The other 5 supplement rows in the top 20 are in x61y59 and x63y58, which are not B1 cells.

**New finding: 48 of B1's 3,119 null hosts are v1 flags now in the merged view.**
- 17 were in B1's calibration split (60y62, 61y61, 62y57), which set B1's threshold.
- 31 were in the held-out split (61y65, 62y63, 63y57, 63y64), which measured its false-flag rate.
- One of the 48 is the development-control lens L003345 (63y64_212). Its B1 score is 236.

B1's null sample was a random set of field galaxies. It excluded known lenses but not v1 flags. This does not change B1's measured outcome:
- most v1 flags are not lenses;
- none of the 48 reaches B1's threshold;
- none of B1's 6 held-out false flags (T1) is a v1 flag or a merged-view record.

It does mean B1's "null" set was not lens-free by construction, beyond the known-lens exclusion. That is now recorded as a limit, and its effect on T is UNVERIFIED.

**B1 scores of the top-20 rows in its cells:**

| Row | B1 score | B1 split |
|---|---|---|
| #3 61y61_237 | 557 | calibration |
| #8 62y63_217 | 468 | held-out |
| #10 62y63_152 | 611 | held-out |

All three are far below T, and all were scored by B1 as null galaxies.

**The highest B1 score among the 48:** 63y57_125, at 3364 (held-out). It is merged empirical #60, with Î”BIC 731 and Î¸E 1.62â€³. It is still below T, and a diagnostic only.

### B. T3 cohort against the merged ranks

**Overlap:** 65 of the 68 T3 records are in the merged view: 64 fallback objects and 1 recovered lens (L011565).
- 054m53x65y62_109 and _125 are r2's own same-object duplicates. The merged view keeps their twins, x65y61_102 and x64y62_231, and the B1 cohort did not score those twins.
- The other missing record is B1's own L011565 cross-check row.

**Spearman** between B1's score and v2.2's key Î”BIC is 0.15 over the 64 fallback objects (p = 0.24). It was 0.13 (p = 0.28) over r2's 66 records. Agreement is still close to none.

**The edge-case rows hold at their merged fallback ranks (of 525):**
- 58y56_21: #4, B1 rank 2.
- 57y65_87: #20, B1 rank 8.
- 58y55_16: #10, B1 rank 49. Its twin 59y55_110 was dropped.
- 61y64_109: #33, B1 rank 52. It is fit-unstable across machines.
- 56y64_78: #44, B1 rank 65.
- 61y64_73: #232, B1 rank 1.
- 61y64_167: #514, B1 rank 6.
- 62y55_60: #488, B1 rank 9.

Of the merged top 20 in either class, 58y56_21 is still the only host that scores high on both methods.