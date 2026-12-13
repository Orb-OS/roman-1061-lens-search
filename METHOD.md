# Method: Roman Abell 3128 full-field galaxy-scale lens search (13 Dec 2026)

Read-only work on public data. Code: this folder, experiments/roman-fullfield-lens-search, on branch `claude/roman-lens-search-r3` of Orb-OS/orb-skills. The principal tests of each detector were predeclared before their test data were touched; later amendments are documented in the same files:
- [PREDECLARATION.md](PREDECLARATION.md) (v1);
- [v2/PREDECLARATION_v2.md](v2/PREDECLARATION_v2.md) (v2, including amendments D4 to D8);
- [v3/PREDECLARATION_v3.md](v3/PREDECLARATION_v3.md) (its exclusion amendment was written after 58 held-out records existed);
- `frontier/PREDECLARATION_B1_B2.md`.

Nothing here is a discovery claim. Anything not checked is marked UNVERIFIED.

## 1. Data

- **Source.** NASA Roman Wide Field Instrument (WFI) commissioning programme 1061 (Abell 3128). These are the Level-3 (L3) skycell coadds from the Mikulski Archive for Space Telescopes (MAST), calibration software 1.2.0.
- **Coverage.** 118 skycells of 5000 × 5000 pixels at 0.055″ in each of F062, F106, F146, F158 and F213: 590 coadds, 229.9 GB. Each skycell has an F146 source catalogue.
- **Inventory.** It comes from the MAST Roman mission search (`inventory.py`; the product manifest is `inventory/1061-skycell-products.json`; `inventory/1061-rows.json` holds the search results).
- **Fetching.** Files are fetched one at a time, with byte-count checks, SHA-256 receipts and a resumable ledger (`fetch.py`).
- **Catalogued lens candidates.** ECLIPSE, the expert-graded strong-lens candidate catalogue from Euclid Data Release 1 (Zenodo 19654904), lists 9 candidates in the footprint: grades A 2, B 5 and C 2.
  - 7 are scorable, 2 of them grade C.
  - L004229 sits in an L3 catalogue gap; L009995 is at a cell edge.
  - These are candidates with expert grades, not confirmed lenses.

## 2. Stage 1: v1 flagging

- **Hosts.** Extended F146 sources (`is_extended`) with Kron AB magnitude 15 to 22 (`cell.py`, `select_hosts`). Across the 118 cells this gives 36,256 host records, 33,887 of them searchable (the others are too close to an edge or a gap). These counts were reproduced by the independent pack review.
- **Pipeline, per host:**
  1. Detection image: the inverse-variance stack of F106, F146 and F158.
  2. Host model: per 1-pixel ring out to 4″, a robust fit of azimuthal harmonics m = 0, 2, 4, 6 and 8, clipping positive outliers.
  3. Residual signal-to-noise (S/N): the residual smoothed with the PSF, divided by its own robust scatter.
  4. Segments above S/N 2 between 0.35″ and 3.2″ are measured for S/N, radius, width, azimuthal extent, tangential alignment, curvature and a counter-image wedge; each segment is then measured in each band.
  5. Cuts chosen by rule A2, fixed before any feature was seen: the most complete combination with a null rate of 2% or less. It was calibrated on random sky positions and on simulated lenses injected into real hosts. The adopted cuts (`calibration/cuts.json`) are T 200, min_az 60, max_radw 0.6, no curvature cut and min_bands 2, with a null flag rate of 1.58% on 1,200 calibration nulls.
- **Recall is low.** The held-out objective is 0.21, with a false-alarm rate of 1.9% per position. It is a wide net.
- **Output.** The canonical flag list holds **651 flags in 106 cells**.
- Amendment D4 (no bright limit) applies to later processing of catalogued lenses, not to this host selection.

## 3. Stage 2: v2.2 lens-model statistic

- **Models.** A singular isothermal ellipsoid with external shear (SIE + shear) lensing an elliptical source, plus one compact nuisance blob, fitted jointly with a two-component host. The alternative is the same host with two compact blobs.
- **The statistic (v2/v2core.py, `process`).** With χ² for each model, the effective pixel count n_eff, the parameter counts k and the number of bands n_b:

      ν_alt = max(1, χ²_alt / max(1, n_eff − k_alt − 2 − 4 n_b))
      S = (χ²_alt − χ²_lens) / ν_alt − (k_lens − k_alt) · ln(n_eff)

  - k_lens = 17 and k_alt = 10. The denominator of ν_alt is floored at 1.
  - Dividing by ν_alt stops badly modelled bright structure from inflating the score.
  - S is a **modified ΔBIC**, the Bayesian information criterion difference. It is not a standard BIC.
  - A host is screened (S = 0) when its brightest residual segment is below S/N 5.
- **Gate.** Every one of these: an eligible, unscreened fit; S > 0; the source multiply imaged; and a stage-1 tangential result other than FAIL.
- **Ensemble (amendments D6 and D7).**
  - Gated hosts get five fits from jittered centre starts. **The ranking value is their median**.
  - Hosts that are not gated are ranked by their single-start S (v2/ranked_v22.py).
  - Edge and unscored records carry a placeholder (−10³⁰), which is never a score.
- **Threshold (amendment D8).** T = 5000 is the smallest grid value at which 2% or fewer of the training non-lens records meet the detection rule. Of 120 records (118 distinct hosts), 3 exceeded T and 2 met the rule.
  - In the field, 4 empirical and 24 fallback statistics exceed T; 4 and 22 are gated; 3 and 22 meet the full detection geometry.
  - At T the control L003345 was detected at 0 of 9 offsets, although it met the separate confirmation rule (T_c = 500 with a graded counter-image) at 8 of 9.
  - So exceeding T is not a detection. v2.2 output is a ranked feature list.
- **Recorded features.** These are not gates: a graded counter-image log-likelihood ratio (LLR), arc-against-host colour, tangential alignment and curvature.
  - When the model's counter-image falls on the host or arc, the result is MERGED. The LLR then does not test a separate image; it is usually 0 by construction.
- **θE** is the Einstein radius of the fitted lens model, conditional on that model. The tables show its range over the five fits.
- **PSF.**
  - Empirical, built from unsaturated stars, where a cell has enough of them.
  - Otherwise a Gaussian at the cell's recorded full width at half maximum (FWHM). These "fallback" scores are indicative only and never ranked with the empirical list.
- **Routes.**
  - Most empirical scores use the full coadd and its error map.
  - The 13 Dec supplement scored 12 empirical records from stored cutouts (NPZ files) with the cached cell PSF and an error plane estimated from the cutout. Its equivalence to the full coadd is UNVERIFIED.
  - One host has both: empirical #1 scored 9094 on the cutout route and 8077 on the full coadd in an earlier v3 run.
- **Lists and counts.**
  - **r2 (frozen).** 533 records.
  - **The supplement.** 118 records, the flags r2 had missed. Together the two lists hold 651 records; 641 of them have a numerical statistic. One of the 641 is a screened zero.
  - **The merged view.** One record per object per PSF class. The same-object rule is a separation of 1.0″ or less with a magnitude difference under 0.75. The choice of which record to keep never looks at the score.
    - Of 17 same-object pairs, 8 collapse to one record and 9 keep both records.
    - It gives 634 unique objects: 112 empirical (107 with a statistic), 525 fallback, 4 not scored and 2 recovered catalogued candidates.
    - 632 of the 634 objects have a numerical statistic in the merged view.

## 4. Stage 3: v3 calibrated ensemble

- **Features.** The v2.2 features, a rival-model indicator (blend and ring against lens) and pixel-level arc signatures: structure-tensor ridges (S2) and persistent homology (S4). Parity and the dust test were computed but are **not** in the fitted feature vector.
- **Training and threshold.**
  - A logistic model trained on injections into two training cells.
  - The pass threshold is 2.6142, applied to the calibrated log-odds plus a prior term. It was frozen before any held-out data were seen.
- **Domain.** Full coadds with an empirical PSF and error maps only. That covered the 53 r2 empirical records; supplement rows were not in the v3 run.
- **Measured.**
  - Held-out false-pass rate: 3 of 200 null records (196 distinct hosts), 1.5% (95% confidence interval (CI) 0.31% to 4.32%): 3 of 120 prior-selected draws and 0 of 80 drawn from all hosts. One of the three is empirical #1 of the current list.
  - Real-like injection recall: 0 of 16, on the training evaluation partition, which is the only one with injections.
  - Catalogued candidates: 0 of 7 (0 of 5 for grades A and B). Five of the 7 were scored with a borrowed PSF.
  - It does not beat v1.
  - It is a **measured negative**.
- The 3 of 200 rate applies to null records drawn at random. It cannot be turned into an expected number of chance passes among the 53 preselected v1 flags.

## 5. Frontier prototypes (both measured negative)

- **B1, residual mining.** Model every host, then flag hosts whose leftover pixels are unexplained.
  - The threshold is 7910.83, the 99th percentile of 1,578 calibration hosts, frozen before held-out scoring.
  - T1 passed: the held-out false-flag rate is 6 of 1383, 0.43%.
  - T2 failed: bright-arc recall is 0 of 249.
  - T3 failed: L011565 ranks 16 of 67.
  - B1's null sample did not exclude our v1 flags: 47 of its 2,961 eligible null hosts are v1 flags (48 of 3,119 before eligibility cuts). Removing the 17 in calibration would move the threshold to 7912.01.
- **B2, detection-free population inference.** Estimate the number of lenses from field-wide residual statistics.
  - It failed calibration: 68% coverage is 7.0% against a 60% to 76% target.
  - It failed the null test: at a true rate of zero, 60% of mocks excluded zero.

## 6. CNN cross-check

- **Model and data.** A convolutional neural network (CNN), pretrained on simulated lenses and non-lenses rendered onto real hosts from this field (40,382 training and 4,047 validation cutouts).
  - Model A is the pretraining checkpoint with the lowest validation loss, epoch 45. Later epochs over-fitted.
  - Model B is fine-tuned from A, adding a contaminant class trained on real hard-negative hosts from this field.
- **Validation (simulated).** Area under the curve (AUC) 0.977 for A and 0.972 for B. Recall at a 1% false-positive rate: 0.81 for A and 0.76 for B; below θE 0.6″ it is 0.74 and 0.69 (n = 384).
- **Training overlap with the candidate lists.** This is large. Matched by sky position across overlapping skycells, 65 of the 104 empirical objects in the CNN field were pretraining hosts and 57 were B's hard negatives; 71 were seen by at least one model. Comparisons are given on all scored hosts and on hosts each model never saw.
- **Behaviour on catalogued candidates.** B moves 3 of the 7 into its contaminant class.
- **The choice between A and B is post hoc, made on 7 catalogued lens candidates and not validated.**
- **Scoring.** Both models scored the same 10,102 objects in 17 cells; each gave 10,101 numerical scores. The join and statistics are in `cnn_crosscheck/CROSSCHECK.md`, generated by `crosscheck.py` from hash-checked inputs.

## 7. Reproducibility

- **What is published.** The code, predeclarations, results and review records are in this folder. `versions.jsonl` logs every detector version.
- **The candidate tables.**
  - They are generated by `pack/build_tables.py` from the inputs listed with full SHA-256 hashes in `pack/INPUTS.json`.
  - The run stops on any hash mismatch, any repeated ID, ranks that are not 1 to n, or counts that differ from the reviewed values (`pack/COUNTS.json`).
  - The v3 field run is included as `v3/results/field_v3_final.jsonl`. Its ID field was renamed from "key" to "cand_id"; the content is otherwise equal.
- **Environment.** Python 3.12 with numpy, scipy, astropy, asdf and roman_datamodels. The CNN used torch 2.15.0.
- **Cross-machine stability.** The same v2.2 code was recomputed on a second machine for 196 hosts.
  - Spearman was 0.859 for the statistic and 0.894 for θE.
  - 11 hosts changed the sign of their single-start statistic; 8 changed the stage-1 gate.
  - Hence the ensemble median as the ranking value.
- **Large intermediate outputs** are kept outside git with SHA256SUMS files.

## 8. Known limitations

The full list is in the pack. In brief:
- **Small θE.** Model fitting and blind grading have poor sensitivity for θE below about 1″. There is no hard floor; the blind-grading evidence is small.
- **Simulated recall.** Injections are analytic or simulated. Real-lens recall rests on 7 scorable catalogued candidates.
- **Commissioning data.** The PSF and its wings vary. Most hosts had no empirical PSF.
