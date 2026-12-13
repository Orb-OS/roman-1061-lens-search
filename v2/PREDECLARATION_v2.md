# Predeclaration: detector v2 (joint host + lens fit), Roman programme 1061

Written 11 Dec 2026 before any held-out cell (054m53x61y59, 054m53x61y61, 054m53x62y57, 054m53x63y58) has been scored by v2, and before the training run whose numbers fill Part B. Instructed by Ops. Part A is frozen when this file is first saved. Part B is filled from training-split results only, then this file is not changed again before the held-out checkpoint.

Disclosure: the held-out cells were *loaded* once, before this file existed, only to build and cache their empirical PSFs (isolated stars) and sky-noise calibration (`v2work/ctx_<cell>.*`). No host in them was fitted, and nothing from them was inspected beyond the PSF FWHMs printed by that step.

## Part A: frozen now

**Method (v2core.py).** For each host, a 12″ cutout in all five bands; fit region 0.12″ ≤ R ≤ 3.4″.
- Host: double Sérsic (free-n component plus an exponential component), shape shared across bands, per-band amplitudes, convolved with the cell's empirical per-band PSF (median of ≥ 8 recentred isolated stars; Gaussian fallback).
- Lens model: host + SIE (θE, q, φ; centred on the fitted host light centre) with external shear + an elliptical exponential source with per-band amplitudes + one unlensed nuisance blob.
- Alternative: host + two unlensed elliptical exponential blobs. Same nuisance freedom; the lens model has 5 more parameters.
- Pixel variance: (s·err)² + (0.03·host model)², with s and the correlated-noise factor f per band measured on 600 random source-free sky patches per cell (f = aperture-sum variance in 0.3″ apertures / independent-pixel expectation). χ² and N are divided by f.
- Stages:
  1. Host-only fit on the detection stack, with three rounds of clipping. Residual segments centred beyond 3.1″ are masked as neighbours.
  2. Pre-screen: a residual segment at 0.3–3.2″ with aperture S/N ≥ 5 is needed; otherwise the score is 0 and nothing is fitted.
  3. Stack fits with the host shape fixed. Lens starts are the best 3 of a back-projection grid (θE 0.3–3″ × q × PA) plus 2 starts nested on the best alternative solution.
  4. A joint fit on all five bands: lens + source + nuisance + per-band host amplitudes.
- The host *shape* stays fixed at the clipped stage-1 fit in stages 3–4. Freeing it in a short polish made ΔBIC unstable at the ±500 level in development tests.
- Ray tracing in the fitter is at native pixels. Injections are traced at 4× oversampling.
- **Score** = ΔBIC = (χ²_alt − χ²_lens)/max(1, χ²_ν,alt) − 5 ln N_eff.
  - χ² and N_eff already carry the correlated-noise factor f.
  - Dividing by the alternative model's reduced χ² is a model-error correction. Without it, badly modelled bright structure gave ΔBIC of order 10⁵ on non-lens hosts in development tests.
  - The alternative model also gets a start derived from the best lens solution, so both models get the same optimisation effort.
- θE uncertainty: Laplace approximation from the final Jacobian, scaled by max(1, χ²_ν). This is not a posterior.

**Physical checks, from the fit.**
- *Multiply imaged:* the unconvolved model has ≥ 2 image components (> 10% of peak, ≥ 3% of flux), or the images merge into one arc whose observed extent is ≥ 90° (and model extent ≥ 120°).
- *Counter-image:* refit with the predicted counter-image aperture masked. Predicted S/N combines per-band predicted aperture flux over σ_b = max(statistical with f, scatter of the same aperture rotated in 15° steps to ≥ 4 free azimuths). PASS if predicted ≥ 5σ and observed ≥ 3σ and observed/predicted ≥ 0.3. FAIL if predicted ≥ 5σ and either condition fails. NOT_TESTABLE if predicted < 5σ, fewer than 4 null azimuths, or one image only. MERGED is the merged-arc case above.
- *Colour consistency:* across images with observed S/N ≥ 5, flux-ratio t for F062/F146 and F106/F213. FAIL if any |t| > 3; NOT_TESTABLE with fewer than 2 such images.
- *Tangential:* long axis of the observed primary-image residual within 30° of tangential (PASS); FAIL if > 30° with length/width ≥ 1.5.
- *Curvature (lens-centred circle test):*
  - Circle centres are scanned along the line from the lens through the arc centroid. cost(t) = Σw(|p−c_t| − r_t)², taken over the observed primary-image residual pixels (S/N > 2).
  - The allowed centres are those with cost ≤ cost_min·(1 + 4/N_beams). A straight line is costed by the minor-axis variance.
  - **PASS:** an allowed centre lies within max(0.3″, 0.35 R_arc) of the lens, the straight line is excluded, and tangential is PASS.
  - **FAIL:** no allowed centre lies within that tolerance.
  - **UNINFORMATIVE:** a straight segment fits as well, or the arc is shorter than 3 × PSF FWHM or has length/width < 2. An arc spanning ≥ 180° is always measured, and for it tangential means centred within tolerance.
- *Colour:* aperture errors also include 0.03 × the host-model flux in the aperture, added in quadrature.

**Decision levels (v2core.decide).**
- *Detected:* score ≥ T, multiply imaged, and tangential not FAIL.
- *Confirmed:* detected, counter-image PASS or MERGED, colour not FAIL, and curvature PASS.

An injection counts as recovered at a level only if the fitted θE is within 30% of the true θE.

**Rule T1 (threshold).** T is the smallest value on {10, 20, 30, 50, 80, 120, 200, 300, 500, 1000} at which the detected rate on TRAINING non-lens hosts (matched and general populations pooled) is ≤ 2%. If none qualifies, T = 1000 and the result is reported as uncalibrated.

**Injections (inject_v2.py), matched to ECLIPSE grade A/B.**
- *θE.* ECLIPSE (Zenodo 19654904) has no Einstein-radius column (checked: the CSV header has no θE or radius field). So θE follows the Euclid Q1 strong-lens literature, mostly 0.5–2.5″. The UNVERIFIED recollection is a median near 1″ with a tail to 2.5″; the published distribution could not be checked offline. Injections therefore use the fixed reporting grid 0.5/0.8/1.2/1.8/2.5″ and all results are per θE, so no prior weighting is applied.
- *Hosts.* Real red massive hosts in training cells only: F146 kron AB 18.5–21, is_extended, F062−F146 core colour in the red half, ≥ 8″ from any ECLIPSE object.
- *Lens.* SIE aligned with the host (q from catalogue ellipticity ±0.1, PA ±10°) plus shear 0–0.05.
- *Source.* Exponential, r_e log-uniform 0.05–0.25″, plus 0–3 clumps (10–40% of flux). Power-law SED with F062−F146 ~ N(0.8, 0.4); 0.8 is L003345's measured arc colour. β/θE = 0.6√U. Total lensed F146 AB is uniform in 21.5–25.0; L003345's arc is about 24.8 in a 10% isophote aperture.
- *Rendering.* 4× ray-traced and convolved with the PSF of a different cell (a deliberate PSF mismatch). Source photon noise is not added (limitation).
- *Samples* (sized to the machine, which is shared with a running search job at about 30 s per fitted host). Per training cell: 20 hosts × 5 θE × 1 realisation, plus 20 un-injected matched hosts and 40 general hosts (v1 host definition, F146 15–22). Held-out: 10 hosts × 5 θE × 1, plus 10 matched and 20 general per cell. Seeds: train 20261214, held-out 20261215.

**Rule CR (confirmable range), stated before the held-out run.**
- θ_conf is the smallest grid θE such that both:
  - (i) the confirmed recall is ≥ 50% at that θE and every larger grid θE, pooled over the injected magnitude distribution;
  - (ii) the confirmed false-alarm rate on non-lens hosts with fitted θE ≥ that grid value's lower bin edge (edges 0.63/0.98/1.47/2.12″) is ≤ 0.1 × the rate at fitted θE < 0.98″ (when that is > 0), or has a 95% upper limit ≤ 2%.
- The same rule restricted to lensed F146 < 23.5 is reported as the bright-arc confirmable range.
- **The reported confirmable range is the held-out one.** The training value is shown alongside. If no grid value qualifies, v2 states "no confirmable range" for that magnitude set.

**Checkpoint.** The held-out cells are run once with the Part B T and the code at the commit recorded in Part B. They are evaluated with evaluate_v2.py, and one line is appended to versions.jsonl. No change follows a held-out look. The Windows laptop flag rescoring (rescore.py) runs after the checkpoint.

## Development amendments (before the training run that fills Part B; no held-out data used)

D1 (11 Dec, after a 33-record development training run, kept in v2work/dev_run1, and synthetic tests): v2 had a free Kasa circle fit. Injections with correctly recovered θE failed it (R_curv/R 0.2–0.6 on short, PSF-thick arcs), and colour FAILs on equal-SED injections showed that the colour errors omitted the host systematic. The curvature and colour rules above are the replacements. The development run is not used for Part B.

D2 (11 Dec, from the training split only, using stored check outputs and with no refit). On the partial training run, MERGED images were common on non-lens hosts: 26 of 60 hosts, from ring-like host residuals. A counter-image PASS was rare on non-lens hosts (4 of 60) but common on injections with correctly recovered θE (18 of 49). So the confirmation rule is chosen by **rule C1** from a fixed menu (v2core.CONFIRM_RULES):
- the menu:
  - Ra (the original): counter PASS or MERGED, colour not FAIL, curvature PASS;
  - Rb: counter PASS, colour not FAIL, curvature PASS;
  - Rc: counter PASS, colour PASS, curvature not FAIL;
  - Rd: counter PASS, colour PASS, curvature PASS;
- the threshold: T_c ∈ {0} ∪ the T grid;
- the objective: maximise the mean confirmed recall (θE within 30%) over θE 0.8/1.2/1.8/2.5″, subject to a pooled training non-lens confirmed rate ≤ 2%;
- ties go to the stricter rule (Rd > Rc > Rb > Ra), then the higher T_c.

The detection level keeps rule T1. Rule CR is unchanged and uses the C1 confirmation.

## Part B: from training only

Filled 11 Dec 2026 from the training run (cells 054m53x60y62 and 054m53x63y64, 321 records: 200 injections, 40 matched non-lens hosts, 80 general hosts, 1 known lens), evaluated with `evaluate_v2.py --train` (output `v2work/eval_train.json`). No held-out host had been fitted.

- **Rule T1 (detection):** no grid T reaches a ≤ 2% training non-lens detected rate. T = 1000, **uncalibrated**: the detected rate at T = 1000 is 19/120 = 15.8% (matched 22.5%, general 12.5%). The detection level is therefore a candidate list, not a claim.
- **Rule C1 (confirmation):** rule **Rc** (counter-image PASS, colour PASS, curvature not FAIL) at **T_c = 500**. Training non-lens confirmed rate 0/120 (95% UL 2.5%); mean confirmed recall over θE 0.8/1.2/1.8/2.5″ = 0.131. Set in v2core.CONFIRM_RULE = "Rc"; rescore.py defaults T = 1000, T_c = 500.
- **Training confirmed recall (θE within 30%), pooled over magnitude:** 0.5″ 0/40, 0.8″ 4/40 (10%), 1.2″ 8/40 (20%), 1.8″ 8/40 (20%), 2.5″ 1/40 (2%). Bright arcs (F146 < 23.5) peak at 38% (1.2″, 21.5–22.5).
- **Training detected recall at 2.5″ is 0/40:** the 3.4″ fit region and the 3.0″ grid top cannot hold a 2.5″ ring's outer image. This is a design limit of v2, not a sample effect.
- **Rule CR on training:** no grid θE reaches 50% confirmed recall, so **training: no confirmable range** (pooled and bright).
- **Known lens L003345 (training cell, not used to tune):** score 1161, θE 0.596 ± 0.004″; counter PASS, colour PASS, tangential PASS, curvature UNINFORMATIVE; detected and confirmed under Rc / T_c 500.
- **Code for the held-out run:** base commit a7df006a plus the uncommitted v2/ files with these SHA-256 prefixes: v2core.py da17faf9d59d3dfa, inject_v2.py 0359b8bde2cf5bbd, run_v2.py 80c83ce806fc9729, evaluate_v2.py b45863c1b85f59e5. (rescore.py and test_v2.py do not affect the held-out run.)

## Post-checkpoint record (11 Dec 2026; written after the held-out run, changes nothing above)

**Checkpoint.** The held-out cells were scored once with Part B's settings (`v2work/heldout_<cell>.jsonl`, 320 records). evaluate_v2.py appended one line to ../versions.jsonl. Held-out results: detected non-lens rate 45/120 (37.5%); confirmed non-lens rate 1/120 (0.8%, 95% UL 3.9%). Confirmed recall by θE: 0.5″ 1/40, 0.8″ 2/40, 1.2″ 6/40, 1.8″ 5/40, 2.5″ 1/40. **Rule CR: no confirmable range** (held-out and training, pooled and bright).

**D3, acceptance tests (instructed by Ops via the lead).** These were added after the checkpoint and do not alter it.
- (1) Host selection must keep the real ECLIPSE deflectors. `eclipse_hosts.py` checks v1's host cuts against every ECLIPSE position, using cell footprints from inventory/1061-rows.json and the local catalogues. The host list it first defined (F146 15–23, extended or not) is superseded by D4.
- `known_v2.py` scores every ECLIPSE position directly. These position-seeded fits are independent of any catalogue cut, and it also scores the nearest v2 host.
- (2) The headline metric is recall on real ECLIPSE grade A/B lenses, as k of n, at the Part B thresholds (T 1000, Rc / T_c 500), whose held-out false-alarm rates are given above. Edge and gap cases are excluded and named.

**D4, host selection (11 Dec 2026, instructed by Ops via the lead).**
- *Finding.* v1's host window F146 kron AB 15–22 drops the grade-A ECLIPSE lens L013749 in 054m53x61y64. The L3 F146 catalogue row at 0.04″ is label 2: kron_abmag 14.60, is_extended True, segment_area 139, warning and image flags 0. That row is brighter than the bright limit.
- *v2 host selection* (eclipse_hosts.select_hosts_v2):
  - is_extended;
  - finite F146 kron AB ≤ 23;
  - **no bright limit**.
- *Reason.* Massive deflectors are among the brightest galaxies in a cell, so a bright limit removes exactly the hosts most likely to lens. v1's 15-mag bound was meant to keep saturated stars out, and is_extended already does that job.
- *Top-up.* `rescore.py --added-hosts` scores only the hosts v1 never selected (is_extended and F146 < 15) in any scored cell, so v1-scored cells can be topped up without a rescore.
- *Unchanged by D4.* The checkpoint numbers and Part B thresholds. The training and held-out injection hosts are a separate matched sample (F146 18.5–21).

**D5, finding: v2 is sensitive to the host centre (11 Dec 2026, after the checkpoint; no rule changed).**
- *Evidence.* The same pixels of the control L003345 (054m53x63y64_212) score ΔBIC +1083 (θE 0.60″) when the fit is centred at the catalogue position, offset (+0.1, −0.3) px from the cutout centre, and −3170 (θE 1.08″) at offset (0, 0). The result is deterministic, so this is a local-optimum effect of the starts, not noise.
- *Impact.*
  - The NPZ fallback (rescore.py, score_npz.py) centred on the integer pixel. Both now restore the catalogue sub-pixel centre. With the fix, NPZ plus the cell's own PSF/noise cache reproduces the control: ΔBIC 1277, θE 0.60″, confirmed.
  - With Gaussian-default or borrowed PSF/noise, the control is detected, but θE is 0.43–0.57″ and it is not confirmed.
  - The 9.2″ NPZ is too small for the counter-image null apertures, so counter is NOT_TESTABLE there.
  - NPZ-only scores remain UNVERIFIED.
- *Follow-up for a v2.1, not done here.* Use multi-start over host-centre jitter and keep the best of each model. This must be predeclared and re-checkpointed before use.

**D6, scorer change v2.0 → v2.1: free host and lens centres (11 Dec 2026, instructed by Ops via the lead). THIS CHANGES THE SCORER. Every earlier v2 number, the checkpoint included, is superseded until rerun with v2.1.**
- *Root cause of D5.* Diagnosed on the control. When the catalogue start fell exactly on a pixel centre, the stage-1 host fit stopped at its start values (scipy `xtol` termination after 9 evaluations, χ² unchanged). Every later stage then inherited a wrong host model (χ²ν,alt 2.9, lens θE 1.08″). An offset of 0.001 px was enough to avoid it.
- *Changes, all in v2core.py:*
  - Stage 1 starts the host centre at three jittered positions, (+0.3, +0.2), (−0.3, +0.2) and (0, −0.35) px, and keeps the best χ².
  - The host centre is bounded to ±1 px of the catalogue start (it was ±0.25″).
  - In stages 2–3 the host *shape* stays fixed, but the host *centre* (hx, hy) is free within ±1 px in **both** the lens and the alternative model.
  - The SIE lens centre (lx, ly) is a separate free pair, bounded to ±1 px of the catalogue start, so it may differ slightly from the host centre.
  - The lens model therefore has 7 more parameters than the alternative (it was 5), and ΔBIC is penalised as 7 ln N_eff.
  - The checks use the fitted lens centre.
  - The χ²ν,alt parameter count is corrected: the host shape is fixed, so 2 centre parameters are counted instead of 9.
  - VERSION is v2.1.
- *Acceptance test (offset_test.py).* For each test host, the catalogue start is shifted by 0, ±0.3 and ±0.6 px in x and in y (9 runs). The detected/confirmed verdict must be the same at every offset. Test hosts: the control 63y64_212 (L003345), 62y57_208 and 61y61_129.
- *If it passes,* the training and held-out checkpoint are rerun with v2.1 under the same Part B rules. Rules T1, C1 and CR are re-applied to the v2.1 training run, and the held-out cells are scored once. The result is appended to versions.jsonl as a new line.

**D7, cascade with ensemble and a graded counter-image test (v2.2). Written 11 Dec 2026 BEFORE any D7 test was run. Instructed by Ops via the lead.**

The v2.1 fit is unchanged; v2.2 changes the decision layer and the counter-image test. Every earlier v2 number stays superseded until rerun.

- **61y61_129 is OUT.** It was unconfirmed at all 9 offsets under v2.1 (colour FAIL).

- **Cascade** (v2core API, for mac/maxuse_v2.py):
  - Stage 1: one v2.1 fit per host, `process()`.
  - Gate: `stage1_detected()`. A host is gated if it is a stage-1 detection at the confirmation level: ΔBIC ≥ T_c = 500, multiply imaged, and tangential not FAIL.
    - Why T_c and not T: any host that could end up confirmed must reach the ensemble, and a gate at T = 1000 would itself flip for hosts near T.
  - Stage 2: `ensemble()`, which reruns v2.1 at 5 centre jitters: (0,0), (±0.3, 0) and (0, ±0.3) px. The (0,0) run reuses stage 1.
    - It reports the median ΔBIC and median θE (with their spread).
    - Each check is decided by majority (the mode). Ties go to the more conservative value, in the order FAIL, untestable, PASS.
    - It also reports the median counter-image log-likelihood ratio.
  - Entry point: `cascade()`; decisions come from `decide_cascade()`.

- **Graded counter-image test** (`counter_llr`), in matched-filter S/N units:
  - P is the predicted counter-image S/N from the masked refit. O is the observed S/N projected on the prediction.
  - Under the lens: O ~ N(P, 1 + σ_P²), where σ_P² = σ_cov² + (0.2 P)².
    - σ_cov is the masked refit's covariance (lens block), propagated to P by finite differences, with amplitudes held fixed.
    - 0.2 P is a model systematic.
  - Under no counter-image: O ~ N(0, 1).
  - LLR = ln L(lens) − ln L(none).
  - LLR = 0 (neutral, never a pass) when:
    - P < 3;
    - the model has one image;
    - the images merge;
    - there is no image.
  - Fewer than 4 rotated null apertures no longer makes the test NOT_TESTABLE. The aperture noise becomes 1.5 × the statistical noise (including f) instead. This also applies to the per-image photometry used by the colour test.
  - The categorical counter result is still computed under the old rule with this noise, but D7 does not use it.

- **Decision, rule Rg** (stated before testing; T = 1000 and T_c = 500 as in Part B):
  - Not gated: not detected and not confirmed.
  - **Detected:** median ΔBIC ≥ T, a majority of runs multiply imaged, and the tangential mode not FAIL.
  - **Confirmed:** all of the following hold:
    - median ΔBIC ≥ T_c;
    - a majority of runs multiply imaged;
    - tangential mode not FAIL;
    - **median counter-image LLR ≥ 5**;
    - colour mode PASS;
    - curvature mode not FAIL.

- **Acceptance.** The 9-offset test (0, ±0.3 and ±0.6 px in x and in y) under the full cascade, on the Windows laptop. Hosts: the control 63y64_212 and 62y57_208. Detected and confirmed must each keep the same value at ≥ 8 of 9 offsets, for both hosts. One fix pass is allowed, then a report. No checkpoint rerun until it passes.

**D7 result and fix pass F1 (11 Dec 2026).** Full tables are in the lead's report. Results under D7 as stated:
- **62y57_208:** detected 9/9, confirmed 8/9 (the exception is +0.6x, MERGED, LLR 0). PASS.
- **Control 63y64_212:**
  - Confirmed 8/9. PASS.
  - Detected 4/9 (5/9 not detected). FAIL. The ensemble median ΔBIC sits at 907–1111, straddling T = 1000.
  - At +0.6y the single stage-1 fit collapsed (ΔBIC 277, θE 0.52), so the gate at T_c = 500 kept the host out of the ensemble.

*Fix pass F1, stated before its run:*
- The gate becomes ΔBIC > 0 (any lens preference), still with multiply imaged and tangential not FAIL. This keeps one collapsed single fit from blocking the ensemble.
- Nothing else changes. T and T_c are NOT changed: the control's detection result is a threshold-placement issue, and re-placing T on the control would be tuning on a test object.
- The scorer is deterministic, and the gate only changes the outcome where stage 1 is below 500. So only that offset (control +0.6y) is rerun; the other 17 records stand unchanged.

**D7 outcome (recorded 11 Dec 2026, Ops decision (a)):** 8/9 bar met on confirmation; detection failed for the control at T=1000.
- The predeclared bar is not edited.
- F1 rerun at control +0.6y: gated; the 5 jitters scored ΔBIC 277, 282, 225, −86 and 1111 (median 277). Not detected, not confirmed.

**D8, re-deriving the detection threshold T for v2.2 (written 11 Dec 2026 BEFORE the run; instructed by Ops via the lead).**
- *Data.* The frozen TRAINING split only: the non-lens hosts of 054m53x60y62 and 054m53x63y64 recorded in `train_<cell>.jsonl`.
  - 40 matched non-lens hosts (null_matched) and 80 general hosts (null_all), 120 in total.
  - These hosts are already ECLIPSE-excluded (≥ 8″ from any ECLIPSE object).
  - No injection, no known lens, no held-out cell and no field flag is used.
  - Each host is rescored with the v2.2 cascade (`rerun_v22.py`) at its recorded catalogue position.
- *Rule T1 as predeclared,* with the grid extended upward because v2.0 found nothing below 1000:
  - T is the smallest value in {10, 20, 30, 50, 80, 120, 200, 300, 500, 1000, 1500, 2000, 3000, 5000, 10000} at which the v2.2 detected rate (decide_cascade with that T) on the 120 training non-lens hosts is ≤ 2%, i.e. ≤ 2 of 120.
  - v1's adopted rate is 0.0187. On 120 hosts that also means ≤ 2 detections, so the two criteria coincide here.
  - If no grid value qualifies, T = 10000 and it is reported as uncalibrated.
  - T_c (500), the rule-Rg confirmation and LLR_C (5) are unchanged.
- *Freeze.* The chosen T, with the SHA-256 of the null-rescore JSONL and of v2core.py, is written into this file as "D8 FROZEN" before anything touches the control or any held-out or real lens.
- *Then, once only:* the control 63y64_212 is re-tested with the 9-offset cascade test (the D7 records, which are deterministic), and its detected verdict is decided under the frozen T. The result is recorded here whatever it is, and also appended to ../versions.jsonl.
- *Training injections* are rescored afterwards for recall reporting only; they do not influence T. In the ensemble, injected stamps are re-rendered at each jittered cutout centre.
- *Interim status.* Until D8 is frozen and the control re-tested, all v2.2 field output is a RANKED LIST (features: ΔBIC, θE, counter-image LLR, checks), NOT a detection claim.

**Bug fix B1 (11 Dec 2026, found by the v3 builder; a bug fix, not a method change).**
- *The bug:* `ensemble()` passed the same injection stamps to every jitter. Stamps are cut on the integer grid of round(x), round(y).
  - When a ±0.3 px jitter changed round(x) or round(y), the injected source landed 1 px away from its sky position relative to the data.
  - On the synthetic test the misplacement was 0.056 against a 0.238 peak.
- *The fix:* `realign_stamps()` shifts the stamps by the integer change in the cutout centre before each jittered `process()` call.
- *Test:* `test_ensemble_injection_alignment` in test_v2.py. It fails on the pre-fix behaviour and passes after the fix.
- *Scope:* this affects only calls with `inject` (injections), i.e. v2.2 injection recall and anything derived from injections.
  - Real-host results are unaffected: the D7 offset tests, the F1 rerun, L013749 and field scoring all have inject=None, and the code path for them is identical.
  - No v2.2 injection result had been produced before this fix, and D8's T uses nulls only.

**D8 FROZEN (11 Dec 2026, written before the control or any held-out or real lens was touched under it).** T = 5000.
- *Rule:* D8 T1, the smallest grid value with a training non-lens detected rate ≤ 2%. At T = 5000 it is 2/120 = 0.0167, which also satisfies v1's 0.0187.
- *Training non-lens detected rate by T:* 1000: 20/120 (16.7%); 1500: 13; 2000: 10; 3000: 5; 5000: 2; 10000: 0.
- *Other figures:* 49 of 120 nulls gated. Confirmed rate at T_c 500: 1/120 (0.8%). The highest null ensemble medians were 6146, 5550, 4304 and 4158.
- *SHA-256:*
  - d8_nulls_054m53x60y62.jsonl: 253d639be96a773fea1245e9e655b06cbb0709ff128d7b6d6caf3bb1f4013773
  - d8_nulls_054m53x63y64.jsonl: 19fcafd302c04cad066de0486cddef4df14d1e6f647049a14718eaa3f8632476
  - v2core.py: 6c89e6b134decb4273fe82c79af2722fb601a6167c99e07cde01b4f4b95a37e9 (v2.2 with B1)
  - rerun_v22.py: 5a52db010d9724305d7777ebe744fddc38e8c5c1f8e250231171c8821d7f1ce4
  - d8_derive.json: 0ebd5bc5c4683d6989963f0accf0cccd7c51aafa0f937b26bda30261adab85b4
- *Unchanged:* T_c = 500, rule Rg and LLR_C = 5.
- *Next and only control test:* a fresh 9-offset cascade run of 054m53x63y64_212 under T = 5000 (offset_test.py --cascade --T 5000).

**D8 control re-test result (11 Dec 2026, run once under the frozen T = 5000; recorded as it came out).**
- Control 054m53x63y64_212 (L003345, ECLIPSE A) was **detected at 0 of 9 offsets: FAIL** against the ≥ 8/9 bar.
  - The offset_test summary line "False at 9 of 9 (PASS ≥ 8/9)" reports that the verdict was the same at 8 or more offsets; it does not mean the lens was detected.
- It was confirmed (T_c 500, rule Rg) at 8 of 9 offsets. The exception is +0.6y: median 277, counter FAIL, LLR −2.7.
- Median ΔBIC by offset: 921, 907, 1004, 1018, 1007, 1111, 924, 277, 921. θE 0.598–0.604″, or 0.519 at +0.6y.
- These numbers are identical to the D7/F1 records, which confirms the run is deterministic and that B1 does not affect real hosts.
- offset_d8_control.jsonl sha256: 832b71660f5ec8f36c25196275b59fdfdfe5f2931472c8dfdc433b0b4601ed13.
- T is not re-tuned (Ops decision). From here on, v2.2 is an ensemble feature only. Detection claims come from the calibrated v3 ensemble on held-out data.
