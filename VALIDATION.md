# Held-out validation set and version log

Fixed 11 Dec 2026, 07:55 UK. This is Josh's direction via Ops: improve the detector iteratively as a clean, reusable tool; fix a held-out validation set first; tune only on the training split; log recall and false alarms per version. Instructed by Ops.

## Splits (frozen)

- **Training (tuning allowed):** cells 054m53x60y62 and 054m53x63y64. Every calibration used to choose cuts so far (attempts 1 and 2, PREDECLARATION Part B) used only these two cells.
- **Held-out validation (never used to choose anything):** cells 054m53x63y58, 054m53x62y57, 054m53x61y61 and 054m53x61y59. These are the first four of the 13 first-pass cells ranked by SHA-256 of `roman-val-20261211:<cell>`.
  - Injection set: θ_E 0.5/0.8/1.2/1.8/2.5″ × total AB 21–25, 40 hosts per cell per setting.
  - Null: 400 random-sky positions per cell.
  - Seed list `[20261212, x, y]` (differs from training).
  - Same injection model as training (stated limitation: one model family).
- **Known-lens validation:** all ECLIPSE grade A/B systems in the footprint, scored when their cells are processed. L003345 (A) was inspected during development on training cell 63y64, so it is reported separately as a non-held-out positive.

## Metrics logged per version (versions.jsonl, one line each)

For each version:
- version id and git commit;
- recall grid on validation injections, plus the mean over θ_E 0.8–2.5″ × AB 21–23;
- validation null flag rate (per position) with a 95% binomial upper limit;
- ECLIPSE A/B recovered over available;
- per-host runtime.

The training-split numbers are logged alongside, so overfitting is visible as a gap between the two.

A new version may change cuts or the method only using training-split evidence. It is then scored once on validation. A version whose validation recall drops or whose null rate rises past 2% is not adopted for the search.

## Version v1

Version v1 is the PREDECLARATION Part B cuts (commit 7f8830de). It is the version used for the first-pass search.
