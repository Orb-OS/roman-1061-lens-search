# r2 + supplement (merged view) - NOT A DETECTION CLAIM; a view: r2 and the supplement list are unchanged

Built r2 + supplement (merged view) from r2 (533 records) and the 13 Dec supplement (118 records). Classes are never merged. Same-object rule: sep <= 1.0" and |dmag| < 0.75; one record kept per object per class (scored first, then smallest cand_id; score-blind). 651 records = 634 unique objects overall; 17 same-object pairs (6 involve a supplement record).

**How to read these tables (not a detection claim).** Ranks order model features within each PSF class. Both supplement entries with gated median dBIC >= 5000 lie below the approximate 0.9" confirmability floor. Empirical #1 has theta_E 0.280" and fails colour. Empirical #3 has theta_E 0.475" and untestable colour. Fallback #5 has theta_E 0.508" and fails the tangential test, so its stage-1 dBIC of 6875 has no ensemble median. The gate requires an eligible, unscreened fit, positive score, multiple imaging and a tangential result other than FAIL; a positive stage-1 dBIC alone does not gate.

**Route.** 'NPZ + cached PSF' rows were scored from NPZ cutouts with the cached empirical cell PSF and an error plane estimated from the cutout; no r2 record used this route, and score equivalence to the full-coadd route is UNVERIFIED.

**Ordering.** Candidate ranks are separate by PSF class and reproduce frozen r2 ordering, including its bottom placement of the screened zero-score record. The two recovered catalogue matches share a separate appendix.

## Empirical cell PSF: 112 records (53 r2 + 59 supplement) = 112 unique objects; gated 63; gated median >= 5000: 4

| merged rank | host | from | source rank | route | gated | median dBIC | stage-1 dBIC | theta_E | counter LLR | colour | tang |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 054m53x63y58_66 | supplement | 1 | NPZ + cached PSF | Y | 9094 | 7860 | 0.280 | 12247 | FAIL | PASS |
| 2 | 054m53x61y55_83 | r2 | 1 | full coadd | Y | 6898 | 6898 | 0.472 | 8472 | FAIL | PASS |
| 3 | 054m53x61y61_237 | supplement | 2 | full coadd | Y | 5743 | 5092 | 0.475 | 0 | NOT_TESTABLE | PASS |
| 4 | 054m53x61y55_53 | r2 | 2 | full coadd | Y | 5199 | 5320 | 0.572 | 8592 | FAIL | FAIL |
| 5 | 054m53x61y55_214 | r2 | 3 | full coadd | Y | 4920 | 4868 | 0.433 | 269 | FAIL | UNINFORMATIVE |
| 6 | 054m53x61y59_277 | supplement | 3 | NPZ + cached PSF | Y | 4915 | 4866 | 0.967 | 0 | NOT_TESTABLE | PASS |
| 7 | 054m53x61y55_56 | r2 | 4 | full coadd | Y | 4630 | 1864 | 0.837 | 0 | NOT_TESTABLE | PASS |
| 8 | 054m53x62y63_217 | supplement | 4 | full coadd | Y | 4593 | 4593 | 0.483 | 0 | NOT_TESTABLE | PASS |
| 9 | 054m53x59y66_39 | r2 | 5 | full coadd | Y | 4530 | 5302 | 0.769 | 0 | NOT_TESTABLE | PASS |
| 10 | 054m53x62y63_152 | supplement | 5 | full coadd | Y | 4481 | 4481 | 0.733 | 0 | NOT_TESTABLE | PASS |
| 11 | 054m53x59y63_47 | r2 | 6 | full coadd | Y | 4313 | 3865 | 0.487 | 0 | NOT_TESTABLE | PASS |
| 12 | 054m53x61y59_221 | supplement | 6 | NPZ + cached PSF | Y | 4013 | 6284 | 0.569 | 0 | NOT_TESTABLE | PASS |
| 13 | 054m53x61y55_144 | r2 | 7 | full coadd | Y | 3823 | 2499 | 0.346 | 0 | NOT_TESTABLE | PASS |
| 14 | 054m53x59y61_69 | r2 | 8 | full coadd | Y | 3822 | 3822 | 0.959 | 0 | NOT_TESTABLE | PASS |
| 15 | 054m53x61y55_160 | r2 | 9 | full coadd | Y | 3350 | 4608 | 0.557 | 1435 | FAIL | PASS |
| 16 | 054m53x61y59_254 | supplement | 7 | NPZ + cached PSF | Y | 3190 | 1772 | 0.530 | 1981 | FAIL | PASS |
| 17 | 054m53x59y61_55 | r2 | 10 | full coadd | Y | 3166 | 3166 | 0.822 | 469 | PASS | PASS |
| 18 | 054m53x59y61_47 | r2 | 11 | full coadd | Y | 3141 | 3068 | 0.507 | 0 | NOT_TESTABLE | PASS |
| 19 | 054m53x61y59_238 | supplement | 8 | NPZ + cached PSF | Y | 2901 | 363 | 0.502 | 0 | NOT_TESTABLE | PASS |
| 20 | 054m53x57y66_53 | r2 | 12 | full coadd | Y | 2834 | 2716 | 0.929 | 0 | NOT_TESTABLE | PASS |

## PSF-fallback: indicative only, not comparable: 533 records (476 r2 + 57 supplement) = 525 unique objects; gated 346; gated median >= 5000: 22

| merged rank | host | from | source rank | route | gated | median dBIC | stage-1 dBIC | theta_E | counter LLR | colour | tang |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 054m53x63y55_82 | r2 | 1 | fallback PSF | Y | 7808 | 7671 | 0.392 | 35592 | FAIL | PASS |
| 2 | 054m53x64y64_186 | r2 | 2 | fallback PSF | Y | 7363 | 7391 | 0.395 | 8919 | FAIL | PASS |
| 3 | 054m53x60y55_105 | r2 | 3 | fallback PSF | Y | 7356 | 7356 | 0.366 | 4192 | PASS | PASS |
| 4 | 054m53x58y56_21 | r2 | 4 | fallback PSF | Y | 7281 | 7693 | 1.193 | 0 | NOT_TESTABLE | PASS |
| 5 | 054m53x63y56_161 | supplement | 1 | fallback PSF | n | - | 6875 | 0.508 | 36844 | PASS | FAIL |
| 6 | 054m53x58y64_168 | r2 | 5 | fallback PSF | Y | 6549 | 6549 | 0.401 | 4385 | FAIL | PASS |
| 7 | 054m53x60y63_226 | r2 | 6 | fallback PSF | Y | 6531 | 6531 | 0.280 | 263684 | FAIL | PASS |
| 8 | 054m53x60y60_200 | r2 | 7 | fallback PSF | Y | 6519 | 6519 | 0.430 | 17300 | FAIL | PASS |
| 9 | 054m53x63y61_110 | r2 | 8 | fallback PSF | Y | 6481 | 6598 | 0.938 | 0 | NOT_TESTABLE | PASS |
| 10 | 054m53x58y55_16 | r2 | 9 | fallback PSF | Y | 6409 | 6284 | 0.644 | 21923 | FAIL | PASS |
| 11 | 054m53x61y63_221 | r2 | 11 | fallback PSF | Y | 6029 | 6029 | 1.029 | 0 | NOT_TESTABLE | PASS |
| 12 | 054m53x58y64_90 | r2 | 12 | fallback PSF | Y | 5991 | 7163 | 0.517 | 0 | NOT_TESTABLE | PASS |
| 13 | 054m53x59y58_73 | r2 | 13 | fallback PSF | Y | 5973 | 4004 | 1.946 | 96 | PASS | PASS |
| 14 | 054m53x61y54_10 | r2 | 14 | fallback PSF | Y | 5861 | 5861 | 0.441 | 11997 | FAIL | UNINFORMATIVE |
| 15 | 054m53x64y57_176 | r2 | 15 | fallback PSF | Y | 5714 | 5551 | 0.556 | 8594 | FAIL | PASS |
| 16 | 054m53x59y58_81 | r2 | 16 | fallback PSF | Y | 5687 | 6131 | 0.397 | 5961 | PASS | PASS |
| 17 | 054m53x61y60_187 | r2 | 17 | fallback PSF | Y | 5647 | 5647 | 0.561 | 15302 | PASS | PASS |
| 18 | 054m53x64y56_74 | r2 | 18 | fallback PSF | Y | 5630 | 6782 | 2.001 | 2309 | NOT_TESTABLE | PASS |
| 19 | 054m53x64y59_145 | r2 | 19 | fallback PSF | Y | 5610 | 6163 | 0.348 | 0 | NOT_TESTABLE | PASS |
| 20 | 054m53x57y65_87 | r2 | 20 | fallback PSF | Y | 5377 | 5377 | 0.580 | 0 | NOT_TESTABLE | PASS |

## Not scored: 4 records (3 r2 + 1 supplement) = 4 unique objects; gated 0; gated median >= 5000: 0

| merged rank | host | from | source rank | route | gated | median dBIC | stage-1 dBIC | theta_E | counter LLR | colour | tang |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 054m53x56y66_128 | r2 | 1 | full coadd | n | - | - | - | - | None | None |
| 2 | 054m53x60y55_226 | r2 | 3 | full coadd | n | - | - | - | - | None | None |
| 3 | 054m53x63y65_97 | r2 | 2 | full coadd | n | - | - | - | - | None | None |
| 4 | 054m53x63y56_118 | supplement | 1 | full coadd | n | - | - | - | - | None | None |

## Same-object pairs (17)

| A | class | from | B | class | from | sep (") | dmag | dropped |
|---|---|---|---|---|---|---|---|---|
| 054m53x57y62_4 | fallback | r2 | 054m53x58y62_142 | fallback | r2 | 0.001 | 0.005 | 054m53x58y62_142 |
| 054m53x57y63_101 | fallback | r2 | 054m53x58y63_386 | fallback | r2 | 0.002 | 0.034 | 054m53x58y63_386 |
| 054m53x58y55_16 | fallback | r2 | 054m53x59y55_110 | fallback | r2 | 0.001 | 0.003 | 054m53x59y55_110 |
| 054m53x58y60_35 | fallback | r2 | 054m53x58y61_101 | fallback | r2 | 0.002 | 0.056 | 054m53x58y60_35 |
| 054m53x58y63_278 | fallback | r2 | 054m53x59y63_267 | empirical | r2 | 0.004 | 0.008 | none (different classes) |
| 054m53x59y63_172 | empirical | r2 | 054m53x60y63_226 | fallback | r2 | 0.000 | 0.005 | none (different classes) |
| 054m53x60y54_115 | fallback | r2 | 054m53x60y55_376 | fallback | r2 | 0.001 | 0.013 | 054m53x60y55_376 |
| 054m53x60y58_94 | fallback | r2 | 054m53x60y59_87 | empirical | r2 | 0.001 | 0.010 | none (different classes) |
| 054m53x61y54_10 | fallback | r2 | 054m53x61y55_214 | empirical | r2 | 0.000 | 0.006 | none (different classes) |
| 054m53x61y62_131 | fallback | r2 | 054m53x62y62_98 | fallback | supplement | 0.009 | 0.013 | 054m53x62y62_98 |
| 054m53x61y64_327 | fallback | r2 | 054m53x61y65_270 | empirical | supplement | 0.000 | 0.008 | none (different classes) |
| 054m53x63y65_97 | not_scored | r2 | 054m53x62y65_133 | fallback | supplement | 0.004 | 0.023 | none (different classes) |
| 054m53x64y62_231 | fallback | r2 | 054m53x65y62_125 | fallback | r2 | 0.005 | 0.054 | 054m53x65y62_125 |
| 054m53x64y64_79 | fallback | r2 | 054m53x63y64_103 | empirical | supplement | 0.001 | 0.022 | none (different classes) |
| 054m53x65y61_102 | fallback | r2 | 054m53x65y62_109 | fallback | r2 | 0.001 | 0.008 | 054m53x65y62_109 |
| 054m53x61y61_179 | empirical | supplement | 054m53x62y61_207 | fallback | supplement | 0.000 | 0.004 | none (different classes) |
| 054m53x63y56_118 | not_scored | supplement | 054m53x63y57_149 | empirical | supplement | 0.002 | 0.001 | none (different classes) |

Recovered known lenses: 054m53x63y64_212 = EUCL-DR1-L003345, 054m53x59y62_46 = EUCL-DR1-L011565
Known-lens controls: 0. No position: 0.
