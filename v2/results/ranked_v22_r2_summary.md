# Roman field flags: v2.2 ranked list, summary (12 Dec 2026)

**NOT A DETECTION CLAIM.** v2.2 is an ensemble feature only (D8: T = 5000 frozen; the control failed detection 0/9). Detection claims come from the calibrated v3 ensemble on held-out data.

## Counts

- Unique flags: 533 (from 1011 shard records, de-duplicated by key).
- New candidates: 532. Of these:
  - empirical PSF: 53 (6 cells);
  - PSF-fallback: 476 (82 cells), indicative only and not comparable;
  - not scored: 3 (NPZ has no stack plane).
- Recovered known lenses (catalogued, within 3"): 054m53x59y62_46 = EUCL-DR1-L011565 (0.02").
- Known-lens controls: 0. No position: 0.
- Catalogue status: ECLIPSE and SIMBAD ok; VizieR UNVERIFIED (404).

Ranking key: the D7 ensemble median dBIC for gated hosts, otherwise the stage-1 dBIC. The two PSF groups are never merged.

## Top 20 new candidates, empirical PSF

| # | host | median dBIC | theta_E (") | counter LLR | colour | tangential |
|---|---|---|---|---|---|---|
| 1 | 054m53x61y55_83 | 6898 | 0.47 | 8472 | FAIL | PASS |
| 2 | 054m53x61y55_53 | 5199 | 0.57 | 8592 | FAIL | FAIL |
| 3 | 054m53x61y55_214 | 4920 | 0.43 | 269 | FAIL | UNINFORMATIVE |
| 4 | 054m53x61y55_56 | 4630 | 0.84 | 0 | NOT_TESTABLE | PASS |
| 5 | 054m53x59y66_39 | 4530 | 0.77 | 0 | NOT_TESTABLE | PASS |
| 6 | 054m53x59y63_47 | 4313 | 0.49 | 0 | NOT_TESTABLE | PASS |
| 7 | 054m53x61y55_144 | 3823 | 0.35 | 0 | NOT_TESTABLE | PASS |
| 8 | 054m53x59y61_69 | 3822 | 0.96 | 0 | NOT_TESTABLE | PASS |
| 9 | 054m53x61y55_160 | 3350 | 0.56 | 1435 | FAIL | PASS |
| 10 | 054m53x59y61_55 | 3166 | 0.82 | 469 | PASS | PASS |
| 11 | 054m53x59y61_47 | 3141 | 0.51 | 0 | NOT_TESTABLE | PASS |
| 12 | 054m53x57y66_53 | 2834 | 0.93 | 0 | NOT_TESTABLE | PASS |
| 13 | 054m53x59y63_243 | 2717 | 0.56 | 0 | NOT_TESTABLE | PASS |
| 14 | 054m53x59y66_71 | - | 0.68 | 1139 | PASS | FAIL |
| 15 | 054m53x60y59_135 | 2478 | 0.59 | 0 | NOT_TESTABLE | PASS |
| 16 | 054m53x57y66_74 | 2040 | 0.52 | 0 | NOT_TESTABLE | PASS |
| 17 | 054m53x59y61_278 | 1933 | 0.79 | 0 | NOT_TESTABLE | PASS |
| 18 | 054m53x59y61_253 | 1655 | 0.57 | 0 | NOT_TESTABLE | PASS |
| 19 | 054m53x59y63_134 | 1312 | 0.32 | 0 | NOT_TESTABLE | PASS |
| 20 | 054m53x61y55_143 | 1297 | 0.94 | 0 | NOT_TESTABLE | PASS |

## Top 20 new candidates, PSF-fallback (indicative only, not comparable)

| # | host | median dBIC | theta_E (") | counter LLR | colour | tangential |
|---|---|---|---|---|---|---|
| 1 | 054m53x63y55_82 | 7808 | 0.39 | 35592 | FAIL | PASS |
| 2 | 054m53x64y64_186 | 7363 | 0.40 | 8919 | FAIL | PASS |
| 3 | 054m53x60y55_105 | 7356 | 0.37 | 4192 | PASS | PASS |
| 4 | 054m53x58y56_21 | 7281 | 1.19 | 0 | NOT_TESTABLE | PASS |
| 5 | 054m53x58y64_168 | 6549 | 0.40 | 4385 | FAIL | PASS |
| 6 | 054m53x60y63_226 | 6531 | 0.28 | 263684 | FAIL | PASS |
| 7 | 054m53x60y60_200 | 6519 | 0.43 | 17300 | FAIL | PASS |
| 8 | 054m53x63y61_110 | 6481 | 0.94 | 0 | NOT_TESTABLE | PASS |
| 9 | 054m53x58y55_16 | 6409 | 0.64 | 21923 | FAIL | PASS |
| 10 | 054m53x59y55_110 | 6287 | 0.64 | 22014 | FAIL | PASS |
| 11 | 054m53x61y63_221 | 6029 | 1.03 | 0 | NOT_TESTABLE | PASS |
| 12 | 054m53x58y64_90 | 5991 | 0.52 | 0 | NOT_TESTABLE | PASS |
| 13 | 054m53x59y58_73 | 5973 | 1.95 | 96 | PASS | PASS |
| 14 | 054m53x61y54_10 | 5861 | 0.44 | 11997 | FAIL | UNINFORMATIVE |
| 15 | 054m53x64y57_176 | 5714 | 0.56 | 8594 | FAIL | PASS |
| 16 | 054m53x59y58_81 | 5687 | 0.40 | 5961 | PASS | PASS |
| 17 | 054m53x61y60_187 | 5647 | 0.56 | 15302 | PASS | PASS |
| 18 | 054m53x64y56_74 | 5630 | 2.00 | 2309 | NOT_TESTABLE | PASS |
| 19 | 054m53x64y59_145 | 5610 | 0.35 | 0 | NOT_TESTABLE | PASS |
| 20 | 054m53x57y65_87 | 5377 | 0.58 | 0 | NOT_TESTABLE | PASS |

PSF-fallback cells (empirical PSF and err cutouts needed): 56y64, 56y65, 56y66, 57y62, 57y63, 57y65, 58y55, 58y56, 58y57, 58y58, 58y60, 58y61, 58y62, 58y63, 58y64, 58y65, 58y66, 58y67, 59y54, 59y55, 59y56, 59y57, 59y58, 59y59, 59y60, 59y62, 59y64, 59y65, 59y67, 60y54, 60y55, 60y56, 60y57, 60y58, 60y60, 60y61, 60y63, 60y65, 60y66, 60y67, 61y54, 61y56, 61y57, 61y58, 61y60, 61y62, 61y63, 61y64, 61y66, 61y67, 62y55, 62y56, 62y58, 62y59, 62y60, 62y66, 62y67, 63y55, 63y61, 63y63, 63y65, 63y66, 64y55, 64y56, 64y57, 64y58, 64y59, 64y60, 64y61, 64y62, 64y63, 64y64, 64y65, 65y55, 65y56, 65y57, 65y58, 65y59, 65y60, 65y61, 65y62, 65y63

Full tables: ranked_v22_r2.md. Machine-readable: ranked_v22_r2.json and ranked_v22_r2_merged.jsonl.
