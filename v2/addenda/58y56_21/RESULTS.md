# 054m53x58y56_21: own-cell PSF refit, results (13 Dec 2026), instructed by Ops

Run per [PREDECLARATION.md](./PREDECLARATION.md) (commit 71835bc7, sha256 `1ce2c035589161bff415d04b359ca8b8e9bea0c29be27acc72b88162677e1920`, re-hashed before any read: match). Worker refit-58y56_21, Windows laptop only. Independently reviewed 13 Dec 2026 (review-58y56_21: ACCEPT WITH CHANGES, wording only; outcome unchanged; REVIEW.md sha256 f718b8f8…709e; changes C1–C6 applied). Not a detection claim.

**Selection effect (copied from the predeclaration).** Picking one host for its high score is a selection effect. Whatever the refit shows, it says nothing about the other 475 fallback flags, and it is not a discovery claim.

## Outcome: **HOLDS UP**

HOLDS UP is a robustness result: the score survived a change of PSF, noise model and cutout. It adds no independent evidence that this is a lens, and the host still cannot be confirmed (counter-image MERGED, colour not testable).

Rule applied to the D7 ensemble median with the own-cell PSF and the coadd's own err: gated (yes); median ΔBIC 6874 ≥ 5000; |θE − 1.193″| = 0.010″ ≤ tolerance max(0.15″, half the jitter range 0.023″) = 0.15″.

## Before and after

| | Before (r2: Gaussian fallback PSF, default noise, 167 px review NPZ) | After (own-cell PSF, wide cutout with err) |
|---|---|---|
| gated | yes | yes |
| stage-1 ΔBIC | 7693 | 6979 |
| D7 median ΔBIC | 7281 | **6874** |
| jitter ΔBIC (0,0 / +x / −x / +y / −y) | 7693 / 7281 / 6930 / 5289 / 7580 | 6979 / 7189 / 5864 / 6140 / 6874 |
| θE (ensemble median) | 1.193″ | **1.203″** |
| θE across the 5 jitters | 1.174–1.240″ (half range 0.033″) | 1.187–1.234″ (half range 0.023″) |
| stage-1 θE | 1.174″ | 1.188″ |
| counter-image LLR | 0 (MERGED) | 0 (MERGED: single merged arc spanning ≥ 120°) |
| colour | NOT_TESTABLE | NOT_TESTABLE |
| tangential | PASS | PASS |
| curvature | PASS | PASS |
| multiply imaged (majority) | yes | yes |
| v2core.decide_cascade | (not in the r2 record) | rule Rg label (T_DET 1000, not the D8 bar): detected; confirmed: no (counter-image MERGED, LLR 0; colour NOT_TESTABLE) |
| frozen v3 (B3) | no v3 record for this host in `v3/` (PSF-fallback flags are not scored by `score_flags_v3.py`) | score 1.668, **pass: no** (threshold 2.614); posterior at the predeclared 1e-3 prevalence 0.0025 (the training-prevalence calibration, 0.84, is not a lens probability for this search); v2 stability 1.0; prior top-fraction 0.037. **CUTOUT-DOMAIN: outside v3's calibration domain, report only.** |

Position against the 53 empirical-PSF flags in r2 (report only, list not re-ranked): the new median, 6874, would sit at **2 of 54**, below 6898 and above 5199. The r2 value, 7281, would have sat first.

## PSF

Own-cell PSF from `v2/psf_cell_stars.py` (list, then build) on ranged-read 167 px stamps. `list` found only **11** select_stars in this cell (F146 18.7–22.0, off the 100 px edges), not about 30; all 11 were read and all 11 were usable in every band (≥ 8 needed, so buildable). After the estimator's 80th-percentile outlier cut, **9 stars were kept per band**. PSF npz sha256 `555ea524212b369af82a9c87ffde0606fa1f2c57da0c38bf2c93091d3d172fe5`.

| band | own-cell FWHM | recorded FWHM the fallback used (cell search, n = 11) | difference |
|---|---|---|---|
| F062 | 0.2364″ | 0.2310″ | +0.0054″ (+2.4%) |
| F106 | 0.2440″ | 0.2415″ | +0.0025″ (+1.0%) |
| F146 | 0.2662″ | 0.2631″ | +0.0031″ (+1.2%) |
| F158 | 0.2727″ | 0.2723″ | +0.0004″ (+0.2%) |
| F213 | 0.3240″ | 0.3220″ | +0.0020″ (+0.6%) |
| stack | 0.2618″ | 0.2596″ | +0.0022″ (+0.9%) |

The recorded FWHM was measured from the same 11 stars, so the width agreement is a consistency check, not an independent validation. The shape differs from the Gaussian: the peak is about 1.5× higher, and 10–17% of the flux lies beyond 0.39″, against 0.1–2%.

The widths barely change; the refit differs mainly in PSF shape (empirical against Gaussian), the err map and the cutout. As with L013749, these three changed together, so the ΔBIC change (−407 on the median) cannot be attributed to any one of them.

## Noise

All five bands use the coadd's own err arrays (`npz err`; stack err the inverse-variance combination of F106+F146+F158). Noise calibration is `v2core.noise_calib` on the cutout (200 patches per band): err-map scale s 0.42–0.44, correlated-noise factor f 4.6–6.2.

## Deviations and caveats

- **Cutout width.** L013749's wide err cutout was 437 px (half 218). This host sits at y = 173.1 px, 173 px from the cell's edge, so a 437 px cutout falls off the image (the window returns nothing). The cutout is the widest that fits: **347 px (half 173, 19.1″)**. The v2 fit box (12″, ±109 px) lies wholly inside it. The predeclaration names no width.
- **Process priority.** The glue's below-normal priority call failed silently (a 64-bit handle passed as a 32-bit int). The star reads, PSF build and wide read ran at normal priority; the refit process was set to below-normal from outside about one minute after it started. `run.py` is fixed, but the fix has not been exercised: **UNVERIFIED**. Threads were 1 throughout. Memory was not measured continuously; sampled working sets were 0.12–0.17 GB (peak **UNVERIFIED**).
- **Chunk tables.** The five chunk-table JSONs from the earlier mac1 cutout run of this cell were copied in to save requests; ranges are still checked against each object's ETag (If-Match).
- **v3 v1 input.** The cutout holds no catalogue stars (n_stars_in_cutout 0), so the v1 sigma inside the v3 path falls back to its 0.25″ default: **UNVERIFIED** effect on the v3 score. The v3 number is cutout-domain only.
- **Field names.** The result JSON stores the host id as `cand_id` (`recid.to_disk`). The frozen tools' own intermediate files (star list, progress and ledger) still write `key`, unchanged; they sit outside the repo.
- Committed code was used unchanged: v2core (v2.2, T_GATE = 0), score_wide.WideContext, ranked_v22.features, batch_cutouts, psf_cell_stars and the v3 modules. The new glue is `run.py` and `refit.py` in this folder. The result JSON holds the sha256 of the inputs and of v2core, score_wide and ranked_v22. The other code (refit.py, psf_cell_stars, batch_cutouts, recid, v3 modules) is identified by git history only. The committed run.py is the post-run priority fix, not the version that ran; the as-run glue was not kept (it set threads and priority only).

## Files

Data and results: `<WORKDIR>\addenda\58y56_21\`, with `SHA256SUMS`. The key file is `results\refit_58y56_21.json`.
