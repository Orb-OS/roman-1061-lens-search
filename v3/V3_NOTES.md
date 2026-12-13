# v3 notes: research additions N1–N16, adopted / deferred / rejected

Written 11 Dec 2026 by the v3 build agent, instructed by Ops via the lead.

**Source:** `<ARCHIVE>\02_projects\astro-imaging\roman-fullfield-lens-search-20261211\TECHNIQUE_RESEARCH_ADDITIONS_2026-12-11.md`.

**Ops-adopted changes made in v3 on 11 Dec:**
- one calibrated ensemble score, with no stacked AND-gates;
- a two-sided colour channel;
- θE below 0.8″ with real-like draws;
- a linear "more like these" embedding.

**Correction to the additions file.** The L3 coadd pixel scale is **0.055″/px** (meta.wcsinfo.pixel_scale = 1.527e-5 deg; `cell.PIX` = 0.0549835), not about 0.1″. v3 code takes the pixel scale only from `cell.PIX` (through `v2core.PIX`) and hard-codes no other value. The additions file's statements of the form "θE < 1″ at 0.1″ pixels" therefore overstate how coarse our sampling is by a factor of 2.

"No install" below means numpy, scipy, astropy, asdf, roman_datamodels and gwcs, all already in the venv.

## Status of each addition

### Adopted

**N3. Calibrated ensemble.** `v3/ensemble.py`; `evaluate_v3.py` uses it; predeclared in PREDECLARATION_v3.md A7.
- Members: v1 arc S/N and flag; v2 stage-1 ΔBIC, θE, multiply-imaged flag, v2.2 ensemble median ΔBIC and counter-image LLR; v3 colour features; rival indicators; and a CNN slot (`cnn_logit`).
- Model: L2 logistic stack with a fixed λ = 1, balanced classes, fitted on the training "fit" third.
- Calibration: Platt scaling on the "calib" third. The threshold is the 2% non-lens rate on calib.
- Baseline: a logit-mean of v1/v2/v3, used instead of the stack only if it has higher calib recall on the real-like injections.
- **The prior is a fixed log density-ratio term, not a fitted coefficient.** Injection hosts are drawn from the prior top 25% by design, so a fitted coefficient would learn our sampling, not lens physics. The term's shape (a truncated exponential in top-fraction) is fitted to the ECLIPSE hosts' leave-one-out top-fractions.
- The rival gate is a feature, not a veto (PORT_NOTES R3: it demotes and annotates; the lane's own evidence did not support auto-rejection).
- Real-prevalence posterior: shown with π = 1e-3, UNVERIFIED. It does not affect ranking.

**N8. Real-like θE.** `inject_v3.py`, `run_v3.py`, `evaluate_v3.py`.
- The grid is now 0.3, 0.5, 0.65, 0.8, 1.2, 1.8 and 2.5″.
- Each injection host also gets 2 real-like draws: log-normal, median 0.85″, σ_ln 0.4, truncated to 0.3–2.5″.
- The ECLIPSE A figure (0.85 +0.44/−0.24) is as quoted by the additions file, not re-checked: UNVERIFIED.
- Recall is reported per grid value and in real-like bins: <0.6, 0.6–0.8, 0.8–1.2 and >1.2″.
- The ensemble's choice between stack and logit-mean is made on the real-like injections.

**N5 (first member only). "More like these" embedding.** `v3/embed_v3.py`.
- Method: PCA (randomised SVD) of PSF-matched, host-subtracted stamps in S/N units, fitted with 8 dihedral copies. Similarity is the best cosine over the dihedral copies.
- Seeds: the ECLIPSE hosts. Reported: each one's leave-one-out top-fraction among the field hosts.
- This is **not** self-supervised learning. It is the no-install stand-in the lead allowed.
- What a torch version adds: a learned non-linear encoder (SimCLR/BYOL) trained with err-map noise augmentations, rotation invariance by construction, a linear probe on ECLIPSE plus injections, and the CNN's penultimate layer as a second embedding. Not yet an ensemble member: it becomes one only when its LOO ranks show signal.
- Cost of exact PSF matching: the five-band common PSF (every other band's PSF convolved in) is broader than any single band.

**Two-sided colour (Ops instruction, not a numbered addition).** `v3core.py`.
- New features: `cd_abs_sn` = |cd_mf_sn|, `cd_side` (bluer, redder or host-like at |S/N| 3) and red-excess segments (`cd_seg_red_sn`, `cd_seg_abs_sn`).
- The stack sees both the signed and the absolute value. A redder arc carries its dust verdict (PORT_NOTES R5) as an annotation.

### Deferred

| # | Technique | Reason |
|---|---|---|
| N1 | Original plus host-subtracted input channels | Needs the CNN (torch smoke job only; the full build is not admitted). When built, the inputs should be the raw bands plus v2/v1 host-subtracted bands, injected **before** host fitting so the residuals carry real subtraction errors. The ensemble's `cnn_logit` slot takes its output. |
| N2 | Simulation pre-training then real fine-tuning, with hard negatives | Needs the CNN. Hard negatives are listed for later: v1/v2 flags graded C or X, ECLIPSE grade C, and ring/spiral impostors. Real positives (9) are for a leave-one-lens-out test only. |
| N4 | ≥6 calibrated graders, planted cards, SWAP update | Belongs to review, not to the detector. The ensemble posterior is the natural SWAP prior. Not built here, because it is outside v3's scope (review records, not v3/). |
| N6 | Pre-trained Zoobot or DINOv2 fine-tune | Needs torch plus a weights download: a separate install and Josh's yes. |
| N7 | Multi-class impostor training | Needs the CNN; follows N2. |
| N9 | Augmentations, PSF as an input channel | Needs the CNN. The v3 embedding already uses the 8 dihedral copies. |
| N10 | U-Net arc localisation | Needs torch. Mostly simulation-validated, at higher resolution than ours. |
| N11 | Unsupervised domain adaptation | Needs torch. No published numbers to size the gain. N2 comes first. |
| N12 | Arc versus deflector photo-z | We have no template code without an install. Arc photometry inside 0.6″ is host-dominated. v3's arc-minus-host colours (`cd_arc_dcol`) plus the dust check are the current stand-in. A home-made scipy template fit is possible later (8–12 h). |
| N13 | Stellar-mass or velocity-dispersion prior | Public σ coverage at Dec −52° is UNVERIFIED. A 9-band stellar-mass feature needs DECam photometry (inventory #40) that has not been cross-matched yet. The v3 prior menu stays photometric (magnitude, colour, size). |
| N14 | Blind spectral superposition | Public spectra coverage at Dec −52° is UNVERIFIED and probably sparse. It also needs an archive query (network beyond fetch.py/rangecut.py), so it is outside v3's network rule. |
| N15 | Two-branch network for different resolutions | Needs the CNN. v3 cross-convolves instead. |

### Rejected for this search

| # | Technique | Reason |
|---|---|---|
| N16 | Difference-image classifier for lensed transients | Needs Level 2 per-visit products. L3 coadds share photons (PORT_NOTES R4, inventory #29). This is a separate science channel, not the static-lens search. |

Also not used, from the additions file's "not a fit" list: Space Warps crowd grading (an external send) and agentic LLM lens modelling (spend; it models confirmed lenses, it does not find them).

## Other v3 changes on 11 Dec, and why

- **The base is now v2.2.** v2's agent added D7: the cascade, the 5-jitter ensemble, the graded counter-image LLR and rule Rg.
  - v3 calls `v2core.ensemble` and `v2core.decide_cascade`; nothing is copied.
  - Ports (rival, parity) run only on gated hosts.
  - `v3core.cascade` re-aligns the injection stamp when a jitter moves the integer cutout centre. `v2core.ensemble` passes the same stamp to every jitter, which misaligns an injection by 1 px whenever x ± 0.3 crosses a .5 boundary. This affects v2's own injection runs too, and is reported to the lead.
- **Splits.** Injection and null hosts in the training cells are split into thirds: fit, calib and eval.
- **Held-out cells still carry no injections**, by the original instruction.
- **Missing cutout.** The ECLIPSE grade-C lens L007887 was not fetched: the rangecut per-process request cap (400) was reached after the four A/B cutouts. It is grade C, so the A+B recall is unaffected. The fetch was not re-run to get around the cap.
- **Synthetic cascade check** (`S/v3work/t_cascade.py`).
  - Gated host: 545 s in total (stage 1 + ports + 4 jitter refits).
  - Ensemble median ΔBIC 51,035; θE 1.20; cd_mf_sn 68; rival LENS_PREFERRED.
  - Counter-image LLR 0: the synthetic arc has no counter-image prediction, so v2.2 does not confirm it.

## Embedding result (11 Dec, embed_v3.py on the local cells)

**Run.** 9,652 v2 hosts in 15 cells with all-empirical PSFs (056y63 and 058y60, on a Gaussian fallback, skipped). 32 PCA components fitted on 1,500 hosts × 8 dihedral copies. 85–461 s per cell, about 65 min in total on one worker.

**Leave-one-out top-fractions of the 6 extended ECLIPSE hosts**, each ranked by mean similarity to the other five:

| Lens | Grade | LOO top-fraction |
|---|---|---|
| L013749 | A | 0.84 |
| L003345 | A | 0.53 |
| L016185 | B | 0.09 |
| L011565 | B | 0.69 |
| L011570 | B | 0.82 |
| L012487 | C | 0.17 |

- 1/6 in the top 10%, 2/6 in the top 25%, median 0.61.
- **No signal:** a random ranking gives a median of 0.5.
- The leading components carry host-subtraction residual and noise structure, not arc morphology.
- So the embedding is **not** an ensemble member. It stays as a review aid only ("hosts most like this one"), and as the baseline a torch encoder has to beat.
- Output: S/v3work/embed.npz and embed.json.

## Ops ruling, 11 Dec 2026 (instructed by Ops): v2 as an ensemble feature

**Single-start v2 ΔBIC must never be a stacking feature.**
- The float16 control showed a 1e-6 nudge to err can move v2 ΔBIC by 63–102% on some injections.
- The stack uses one of:
  - the D7 multi-start (5-jitter) ensemble median, `v2core.ensemble` / cascade;
  - the ranked v2.2 output with a stability flag, defined as the jitter spread over |median|.

**The max-use job (c72283ed) records single-start `v2core.process` output only.**
- Use that output for ranking and triage, not as a stack feature.
- Recompute the ensemble medians on the Windows laptop from the returned dataset NPZs: the job returns the host NPZ plus the PSF NPZ, which is all `score_npz` needs.
- This keeps the reviewed job unchanged.

**Grid tolerance (v1.1 `same_grid`):** a known limit, as the reviewer rules. pixel_scale gets about 6.5e-5 relative tolerance, not 1e-9; the observed real band-to-band deviation is 3e-12.

## Ops ruling on pixel signatures after the held-out rerun (11 Dec 2026, instructed by Ops)
- S2 and S4 are the clean stack members. S7 is CONDITIONAL: its low-S/N paired 0.60 and host-only leak 0.58 suggest it reads host properties. It stays out of every claim until it passes a re-test on the galaxy-subtracted residual with nulls matched on host morphology (Sersic n, ellipticity) as well as magnitude and colour (pass rule: leak CI includes 0.5; low-S/N paired <= 0.55; zero-flux paired = 0.50).
- The stack is reported both with and without S7.
- Monday wording uses held-out numbers only (d962b390 onward), never the development AUCs.

## Ops ruling after the S7 retest (11 Dec 2026, instructed by Ops)
- S7 is OUT for Monday. No further Windows laptop time on it. The pack lists it under Future work with the retest result (signatures/results/S7_RETEST.md, 34adcc2c: fails P3, low-S/N paired 0.56 frozen / 0.58 residual-only, p 0.3-0.5, underpowered) and the test that would settle it: a powered low-S/N test (several hundred noise-added pairs) plus a first- versus second-order scattering ablation.
- Monday's signature claim is S2 and S4 only, quoting the disjoint held-out numbers with host-cluster CIs: S2 0.711 [0.618, 0.797], S4 0.632 [0.529, 0.730], S2+S4 0.692 [0.595, 0.781].
- Windows laptop time goes to the calibrated ensemble and the max-use returns.
