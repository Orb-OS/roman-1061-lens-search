# Predeclaration: detector v3 (v2.2 cascade + two-sided colour channel + lens-host prior, one calibrated ensemble score), Roman programme 1061

Written 11 Dec 2026, instructed by Ops via the lead session. **Part A is frozen when this file is first saved complete, before any v3 training or held-out record exists.**

Revision log:
- Part A was revised once on 11 Dec, the same evening and still before any v3 training, held-out or ECLIPSE detector record existed.
- The revision follows Ops-adopted changes from the research additions (V3_NOTES.md):
  - one calibrated ensemble score replaces the stacked (T, K, gate) rule;
  - a two-sided colour channel;
  - θE grid extended below 0.8″ with real-like draws;
  - fit, calib and eval thirds;
  - the v2.2 cascade base.
- No earlier version of Part A was ever applied to a record.
- **Amendment A-1** (11 Dec, after the v3 commit and before any record), following v2's D7-F1, D8 and bug fix B1:
  - The cascade gate is v2core's `T_GATE` (ΔBIC > 0, multiply imaged, tangential not FAIL), not T_c = 500. Ports and the ensemble run on those hosts.
  - Injection re-alignment for jittered runs is done by v2core (`realign_stamps`); v3's own shift is used only with a v2core that lacks it, so stamps are never shifted twice.
  - v2.2 is accepted by Ops as a ranked feature (option a). v2's detection T is re-derived in v2's D8 on training nulls; the v2.2 comparator column uses v2's D8 FROZEN T (`--v2-T`).
- **Amendment A-2** (11 Dec, about 23:00; Ops rulings via the lead). Written before the ensemble (B3) was fitted and before any held-out v3 record existed.
  - It follows the held-out pixel-signature result in `v3/signatures/results/S7_RETEST.md` (commits d962b390 and 34adcc2c): S2 and S4 pass the leakage rule P1–P4; S7 fails P3; S5 is conditional.
  - It uses no held-out v3 record. The training records existing at this point are untouched by it except that features are added.
  - **New members:** S2 (`s2_tang_sn`) and S4 (`s4_h0_tang`), computed by the frozen `signatures/sigs.py` on the frozen `signatures/stamps.residual_stamp` of each record's own pixels. Injections are re-rendered with run_v3's seeds. Script: `add_sigs_v3.py`, applied identically to training, held-out and ECLIPSE records.
  - **Excluded:** S7 and S5.
  - **v2 enters only as the D7 multi-start ensemble:** median ΔBIC (signed log), the gated flag, median counter-image LLR, log median θE, and a stability flag (fraction of the 5 jitter runs with ΔBIC > 0).
    - The single-start features (stage-1 ΔBIC, θE, multiply-imaged, screened) are removed.
    - The logit-mean baseline's v2 member becomes the ensemble median ΔBIC, and it gains S2 and S4 members.
  - **CNN slot:** empty (no CNN logit exists).
  - **Output for the pack:**
    - held-out P(lens) per host = Platt-calibrated probability at the calib class balance; the 10⁻³-prevalence posterior is also given;
    - false-positive rate at the declared threshold with a Clopper-Pearson 95% CI;
    - recall by real-like θE bin with host-cluster bootstrap 95% CIs (2000 resamples);
    - the ranked list of scored held-out hosts above threshold. Part B is filled from training records and the ECLIPSE host features only. After Part B is filled, the held-out cells are scored once and nothing in Parts A–B changes.

Held-out cells (v2's frozen split, unchanged): 054m53x61y59, 054m53x61y61, 054m53x62y57, 054m53x63y58. Training cells: 054m53x60y62, 054m53x63y64.

Disclosure:
- v2 (not v3) has already scored the held-out cells once (v2.0 checkpoint), and v2's agent will re-run them under v2.2.
- No v3 detector feature has been computed on a held-out host.
- The prior's field features (catalogue magnitude and size, aperture colours) were measured in 12 local cells, held-out cells included. These are host properties, not lens evidence, and are used only to standardise and rank hosts.

## Part A: frozen now

### A1. Base fitter and cascade
- v3 imports `v2/v2core.py` (never copied or edited).
- **v3's base is v2.2** (PREDECLARATION_v2.md):
  - D6: v2.1, with free host and lens centres;
  - D7: the cascade. Stage 1 is one v2.1 fit. Hosts that pass the stage-1 gate (`stage1_detected` at `T_GATE`, amendment A-1) get the 5-jitter ensemble (`ensemble`). Decisions use rule Rg (`decide_cascade`): median ΔBIC, majority checks, median counter-image LLR ≥ 5.
- v3's stage 1 is `v3core.process`: `v2core.process` unchanged, plus the v3 features computed from the objects v2 built in that same run. Two hooks wrap `v2core.stage_host` and `v2core.checks` and return v2's values unchanged; test_v3 checks this.
- `v3core.cascade` then calls `v2core.ensemble`. For injections, the stamp is re-aligned whenever a jitter moves the integer cutout centre. v2core.ensemble passes one injection array to every run, which would otherwise misalign it by 1 px. This is a v3-side correction, and v2's own injection runs may need the same fix (reported to the lead).
- **Waiting rule.**
  - When this file was written, D7's acceptance test (9 offsets, ≥ 8/9 stable on 63y64_212 and 62y57_208) was running.
  - v3 heavy scoring (training, held-out, ECLIPSE fits) starts only after PREDECLARATION_v2.md records a D7 PASS.
  - The v2core.py SHA-256 used is recorded in Part B.
  - If v2core changes after Part B, v3 is re-run from training.

### A2. Colour-difference channel (v3core.py)
- Host-subtracted residual per band: data − (v2 stage-1 host shape × per-band amplitude) − per-band background.
- Pairs (F062, F158) and (F106, F213). Full 2D PSF cross-convolution with the cell's empirical stacked-star PSFs (`v3/ports/crossconv.py`: b ⊛ PSF_r, r ⊛ PSF_b; kernels positive-clipped, unit sum; pixels with < 99.5% kernel coverage dropped). No deconvolution, no Gaussian PSF.
- α_p = Σ host_b′ / Σ host_r′ within R ≤ 1.5″ (the host's own colour). D_p = res_b′ − α_p res_r′.
- **cd_mf_sn** (the decision feature): matched-filter S/N of v2's best-fit lensed-source image (template u ⊛ PSF_b ⊛ PSF_r) in D_p, inverse-variance combined over the two pairs.
  - Noise is exact linear propagation of err × s × √f through the kernels and template, plus (0.03 × matched host-blue light)² in quadrature.
  - Positive means the arc v2 drew is bluer than the host, negative redder. It is None when v2 screened the host.
- **Two-sided.** cd_abs_sn = |cd_mf_sn| and red-excess segments (cd_seg_red_sn, cd_seg_abs_sn) are features too: an arc redder than the host counts as colour evidence as well as a bluer one.
- Recorded, not used in decisions:
  - cd_seg_sn: the best tangential blue-excess segment;
  - cd_arc_dcol: arc − host colour per pair, with errors;
  - the dust check (`ports/dust.py`, deflector z = 0.5 assumed, UNVERIFIED), annotated on arcs redder than the host (PORT_NOTES R5).
- Synthetic tests (test_v3.py):
  - the v2 record is unchanged;
  - a blue arc gives cd_mf_sn 86.5 and a host-coloured arc 5.4 (v2.2 base, 11 Dec rerun; all 6 tests PASS);
  - S/N on pure noise has sd 0.98.

### A3. Ports from the earlier lanes (v3/ports/, written by another agent)
- **Rival gate** (`rival.py`): the ring rival is fitted on gated hosts (v2.2 stage-1 detections). LENS_PREFERRED requires the lens to beat both the compact blend (v2's alt) and the ring. It enters the ensemble as a **feature** (LENS_PREFERRED and RING_PREFERRED indicators), never a veto: PORT_NOTES R3 says a failed gate demotes and annotates.
- **Image parity** (`parity.py`): gated hosts with ≥ 2 model images; F158. The source comes from the primary image's residual, is forecast into the counter-image, and power comes from injections into ≥ 20 real sky blocks of the same cell. **Annotation only**: never in a decision. The lane predicts UNRESOLVABLE at Roman resolution.
- **Dust** (`dust.py`): annotation, as A2.

### A4. Lens-host prior (hostprior.py, prior_calibrate.py)
- Features:
  - m146 (F146 kron AB, catalogue);
  - c1 = F062 − F158 and c2 = F106 − F213, measured in 0.5″ apertures after cross-convolution, background from a clipped 4–5.5″ annulus;
  - ln fluxfrac_radius_50.
- Score = wm·z(−m146) + wc·mean(z(c1), z(c2)) + ws·z(ln r50). z is the robust z over the field host population: the v2 host list in local cells whose PSFs are all empirical; 054m53x58y60, on a Gaussian fallback, is dropped.
- **Rule P1.** Menu (wm, wc, ws): w_m (1,0,0), w_c (0,1,0), w_mc (1,1,0), w_mcs (1,1,0.5), w_mcs1 (1,1,1), w_m2c (2,1,0), w_mc2 (1,2,0).
  - Pick the entry with the smallest mean top-fraction (fraction of field hosts scoring above) over the extended ECLIPSE deflector hosts with measurable colours, all grades.
  - Ties go in the order w_mc, w_mcs, w_mcs1, w_m2c, w_mc2, w_m, w_c.
  - Reported: top-10% and top-25% counts for all and for A/B hosts, both in-sample and leave-one-out (rule P1 re-run without each host). **The leave-one-out numbers are the honest ones.**
- Literature motivation (Bolton et al. 2006/2008 SLACS; Gavazzi et al. 2012 SL2S; Euclid Q1 strong-lens papers) is cited from memory and is UNVERIFIED offline. Only the menu shape (bright, red, large) is drawn from it; no number is.
- **v3 scans the prior top 25% of each cell's v2 hosts (TOP_FRAC = 0.25).** The top 10% is reported as an alternative.

### A5. Samples (run_v3.py)
- *Training* (054m53x60y62, 054m53x63y64), seed 20261216:
  - 16 injection hosts per cell from the prior top 25%. Each gets θE ∈ {0.3, 0.5, 0.65, 0.8, 1.2, 1.8, 2.5}″ (type inj) plus 2 real-like draws (type inj_real, A6);
  - 30 null_top hosts (un-injected, prior top 25%);
  - 20 null_all hosts (whole v2 host list).
- Injection hosts and null hosts are each split in turn into thirds: **fit**, **calib** and **eval**. Hosts are disjoint between thirds.
- *Held-out* (4 cells), seed 20261217: 30 null_top + 20 null_all per cell. **No injections in held-out cells**, by instruction: injections go into training cells only.
- Every host is ≥ 8″ from any ECLIPSE object and has its 12″ box inside the cell.
- Every record also carries v1 (cell.process_host + calibration/cuts.json) on the same pixels and the v3/v2.2 cascade record.
- Sample sizes may be reduced in Part B for machine time, before any record exists. Reductions only, same seeds.

### A6. Injections (inject_v3.py)
- Arc SED: L003345's measured v2 per-band arc amplitudes (the only ECLIPSE A/B arc with a measured fit), with a power-law tilt t ~ N(0, 0.5), so arcs both bluer and redder than L003345 occur. The tilt spread is UNVERIFIED: one arc cannot give a scatter.
- Lensed F146 is uniform over 21.5–25.0.
- θE:
  - the grid above, for per-θE recall;
  - real-like draws: log-normal, median 0.85″, σ_ln 0.4, truncated to 0.3–2.5″. This uses the ECLIPSE A typical value as quoted by the research additions file (UNVERIFIED here). L003345's own v2 fit is 0.60″.
- Everything else is v2's inject_v2: SIE aligned with the host + shear, exponential source + clumps, 4× ray tracing, convolved with a different cell's empirical PSF.

### A7. Decision: one calibrated ensemble score (ensemble.py, evaluate_v3.py)
- **Features per record:**
  - v1: log arc S/N and passes_v1;
  - v2: stage-1 ΔBIC (signed log), screened flag, multiply-imaged flag, log θE; v2.2 gated flag, ensemble median ΔBIC and median counter-image LLR (0 when not gated);
  - v3: cd_mf_sn (signed), |cd_mf_sn|, cd_seg_abs_sn, missing flag;
  - rival: LENS_PREFERRED and RING_PREFERRED indicators;
  - CNN: a `cnn_logit` slot, used only if every record has it (none do).
- **Stack.** L2 logistic regression with λ = 1 on robust-standardised features (median, 1.4826 MAD), unpenalised intercept and balanced classes.
  - Fitted on the **fit** third: inj + inj_real against null_top. null_all is excluded from fitting because it comes from outside the scanned population.
- **Prior term (fixed, not fitted).** log f(t), where t is the host's prior top-fraction and f is a truncated exponential on [0, 1] fitted by maximum likelihood to the ECLIPSE hosts' leave-one-out top-fractions.
  - It is added to the calibrated log-odds.
  - Reason: injection hosts are drawn from the prior top 25% by design, so a fitted prior coefficient would learn the sampling.
- **Calibration.** Platt scaling on the **calib** third, then plus the prior term.
- **Baseline.** Logit-mean: v1 S/N, v2 stage-1 ΔBIC and |cd_mf_sn|, each Platt-scaled on fit; their mean then Platt-scaled on calib; plus the prior term.
- **Operating threshold.** The lowest calibrated score at which the calib non-lens rate (null_top + null_all) is ≤ 2%, set separately for the stack and the baseline.
- **Choice.** The stack is used unless the baseline has higher calib recall on the inj_real injections at its own threshold (ties go to the stack).
- **v3 detected** = score ≥ threshold. **v3 confirmed** = v3 detected AND v2.2 rule Rg confirmed (median ΔBIC ≥ T_c, geometry, median counter LLR ≥ 5, colour PASS, curvature not FAIL).
- An injection is found only if it is detected (or confirmed) and θE is within 30% of the truth. θE is the ensemble median when gated, else the stage-1 value.
- Display posterior at prevalence 10⁻³ (UNVERIFIED). It does not change ranking or thresholds.
- **Comparators on the same records:**
  - v1: passes_v1, inside v1's own host window F146 15–22;
  - v2.2: `decide_cascade` at v2's T_DET and T_CONF (1000 and 500 unless v2's re-run changes them).
- Ports are computed for gated hosts only.
- **Embedding** (`embed_v3.py`): reported, not an ensemble member in this version (V3_NOTES.md, N5).

### A8. Frozen test (as v1 and v2), reported side by side for v1, v2.2 and v3
1. **Real ECLIPSE grade A+B recall, k of n,** excluding edge and gap cases (named).
   - Scorable: L003345 (local coadds) and the ranged-read cutouts (data + err, 5 bands) of L013749, L011570, L011565 and L016185.
   - Excluded: L009995 (edge: host 108 px from the edge in both 054m53x62y55 and 054m53x61y55, short of the 12″ box) and L004229 (gap: no F146 catalogue row within 1″ in 054m53x64y55, nearest 52″).
   - Grade C (L012487, L007887) is reported separately.
   - Field-scan recall for v3 = detected AND host in the prior top 25% (leave-one-out top-fraction).
2. **Held-out false-alarm rate** (null_top, null_all, pooled) with exact binomial 95% upper limits, detected and confirmed.
3. **Injection recall per θE** on the training eval third (hosts disjoint from fit and calib), detected and confirmed. It is reported per grid value and for the real-like draws in bins <0.6, 0.6–0.8, 0.8–1.2 and >1.2″. The held-out cells carry no injections, by instruction.

### A9. Rule BEAT: does v3 beat v1 as a field scorer?
Yes only if all three hold:
- (a) on the eval-third injections (grid and real-like), v3 detected recall exceeds v1's, with an exact one-sided McNemar p < 0.05;
- (b) the held-out pooled v3 detected false-alarm 95% upper limit is ≤ 2.5% (v1's held-out validation upper limit was 2.53%);
- (c) on real ECLIPSE A/B, k(v3 detected, host in the top 25% leave-one-out) ≥ k(v1 detected within its host window).

Otherwise the answer is "no", or "not shown" when (a) has no discordant pairs.

### A10. Runtime
Seconds per host: stage-1 v2 fit, colour channel, ports (gated only) and ensemble (gated only), as mean and p90. Seconds per cell = prior features + (TOP_FRAC × hosts) × mean seconds per host.

## Part B: from training only
Filled in stages; each stage is dated. Nothing here uses a held-out detector record.

### B1. Prior (rule P1), 11 Dec, from ECLIPSE host features and field features only
- **Field population:** 7,388 v2 hosts in 12 local cells with all-empirical PSFs: 57y64, 57y66, 59y66, 60y62, 61y55, 61y59, 61y61, 61y65, 62y57, 62y63, 63y58 and 63y64. 054m53x58y60 (Gaussian PSF fallback, 29 hosts) is dropped.
- **Chosen weights: w_mc** (wm 1, wc 1, ws 0). Menu mean top-fractions: w_mc 0.088, w_m2c 0.093, w_mc2 0.098, w_mcs 0.120, w_m 0.130, w_mcs1 0.161, w_c 0.204.
- **ECLIPSE extended hosts with measurable colours (n = 6):**

  | Lens | Grade | Top-fraction | Leave-one-out |
  |---|---|---|---|
  | L013749 | A | 0.001 | 0.001 |
  | L003345 | A | 0.168 | 0.219 (w_m2c) |
  | L016185 | B | 0.037 | 0.037 |
  | L011565 | B | 0.113 | 0.113 |
  | L011570 | B | 0.201 | 0.201 |
  | L012487 | C | 0.010 | 0.010 |

- **Leave-one-out counts:** A+B 2/5 in the top 10% and 5/5 in the top 25%; all grades 3/6 and 6/6.
- **Not measurable:**
  - L009995: edge, 108 px margin.
  - L004229: gap, no catalogue row within 1″.
  - L007887 (grade C): cutout not fetched, because the rangecut per-process cap of 400 requests was reached.
- **TOP_FRAC = 0.25 stands.** Every scorable ECLIPSE host is inside it under leave-one-out. With n = 5 this is weak evidence: the 95% lower limit on the A+B in-top-25% fraction is 0.55.
- **Frozen file:** S/v3work/prior_frozen.json.

### B1b. Embedding, 11 Dec (ECLIPSE seeds only, no detector records)
- **Result:** LOO top-fractions for the 6 extended ECLIPSE hosts: 1/6 in the top 10%, 2/6 in the top 25%, median 0.61, out of 9,652 hosts.
- **Decision:** the embedding does not enter the ensemble (A7). See V3_NOTES.md.

### B2. Base and samples (11 Dec, written before any training record)
- **Base.** v2core.py at commit 40c787a3: LF git-blob SHA-256 `754f720d49aa89d681ba513c40af7efed8803f824ecc2851943096b24a89cf31` (working copy, CRLF: `6c89e6b134decb4273fe82c79af2722fb601a6167c99e07cde01b4f4b95a37e9`). v2.2 with T_GATE 0 and bug fix B1.
  - D7 was decided by Ops as option (a): v2.2 is a ranked feature, and its T will be re-derived in D8.
  - If v2core changes again before the held-out run, v3 is re-run from training.
- **v3 files (SHA-256):**
  - v3core.py f92e88f3e9f78c833bfa52a5471207bc52c6ae8c6889685e73ad2e32c27a46d8
  - ensemble.py f894622c9a2fcc81ad3b839db9028cc48503baa315983ecf148a56f9220cf34c
  - run_v3.py 573218e610b58d3b9ec569c60ab0e801d18b62a843f346c599f4993632758a80
  - inject_v3.py 84ddd80e684058fec59ad74089f90aebdd41b0309601faaddcab96aa32fc8315
  - evaluate_v3.py d62934bf22566cf588607316101c11458a5f6cfc748611f867ce3a4ac505b8be
  - hostprior.py 588ae88c5358f38204cfd554a3128f6c97d286cd47d45353e9ef4cfd686e0389
- **Sample reduction** (allowed by A5; reductions only, same seeds):
  - 12 injection hosts per training cell instead of 16 (4 per third), each with 7 grid θE + 2 real-like draws;
  - nulls unchanged: 30 null_top + 20 null_all per cell.
  - Reason: with T_GATE 0, most hosts get the 5-jitter ensemble, so the cost is about 5 fits per host.

### B3. Ensemble fit (11 Dec, about 23:45, training records only, before any held-out record)
- **Inputs.**
  - Records: S/v3work/sigs_train_054m53x60y62.jsonl (SHA-256 ade2b521…) and sigs_train_054m53x63y64.jsonl (f5fb1c21…). That is 316 records: 216 injections (144 grid + 72 real-like) and 100 nulls.
  - The signatures came from add_sigs_v3.py at commit 2f8350ed, and every re-rendered injection matched its stored truth.
- **Frozen model.** v3/results/v3_model_B3.json, SHA-256 `9756a946b86fc71b2a7e0b70c6f93b71cae0e5a25916b66cbea7317412f52319`. Training summary: v3/results/eval_train_B3.json.
  - **The stack is used.** On the calib third the stack had real-like recall 2/16 at threshold and the logit-mean 1/16, both with 0/34 calib nulls above.
  - **Threshold:** calibrated score **2.6142**, which is the highest calib-null score plus one ulp, since 2% of 34 rounds down to 0 nulls allowed.
  - Prior term λ = 10.32. Fit set: 72 positives and 34 null_top.
- **Training result: honest, and poor.**
  - Stack ROC AUC (injections against nulls): fit 0.90, calib 0.70, eval 0.63. That is clear overfitting, and weak separation out of sample.
  - Single-feature AUCs on the eval third are 0.46–0.64. The best are S4 0.64, v2 ensemble ΔBIC 0.60, cd_seg_abs 0.60 and v2 stability 0.60.
  - Eval-third v3 detected recall at the frozen threshold:
    - grid 1/56;
    - real-like 0/16 (host-bootstrap CI [0, 0] in every bin: 0.0–0.6 0/3, 0.6–0.8 0/4, 0.8–1.2 0/5, 1.2–2.5 0/4).
  - Training non-lens rate: v3 0/100 (95% UL 2.95%).
  - Comparators on the same eval injections:
    - v1: 1/56 grid, 1/16 real-like;
    - v2.2 at T 1000: 7/56 grid, 5/16 real-like, but with a training non-lens detected rate of 18/100.
  - McNemar v3 against v1: v3-only 0, v1-only 2. **Rule BEAT (a) fails.**
- **Interpretation, stated before the held-out run.**
  - At a 2% false-positive operating point, the injected arcs (lensed F146 21.5–25, median about 23) are not separable from their hosts by any current member.
  - The held-out run will measure the false-positive rate of this frozen model, but recall at this threshold is near zero.
  - Nothing here is refitted or re-thresholded after this point.
- **Runtime per host** (training, Windows laptop, 1 thread):
  - stage-1 v2 fit 33 s, colour 0.2 s, ports 5.2 s, D7 ensemble 61 s on the 42% of hosts that are gated, signatures about 7 s;
  - mean total about 106 s, p90 about 215 s.

### B4. Amendment: known-lens exclusion (12 Dec 2026, about 01:50 UTC; instructed by Ops)

This was written while held-out scoring was running and **before any held-out evaluation or FPR was computed**. At this point 58 held-out records existed, and the evaluator had read none of them. The model, threshold and features are unchanged.

- **Rule.** A held-out null host within 3.0″ of a catalogued known lens is not a null. The match uses field_controls.split_field and inventory/known-lenses.json (ECLIPSE 9, SIMBAD 2; VizieR UNVERIFIED).
  - Such a host is removed from the held-out FPR denominator.
  - It is reported separately as heldout_known_lenses, with its v3 score and detection.
- **Field scoring.** A flag within 3.0″ of a known lens is typed "known lens (catalogued)" and reported as a recovered known lens. Known-lens controls (the L013749 stub) and flags without a position are never field flags.
- **Expected effect.** The dry run found 0 held-out null hosts matching a known lens, so the FPR is expected to be unchanged. If any match appears, the FPR is reported both with and without the exclusion.

### B4 note: cell-overlap check (12 Dec 2026, about 02:20 UTC, before evaluation)

v3/overlap_v3.py matched, within 1″ on sky position, the full held-out host pool (3,066 prior_field rows in the 4 test cells) against all 118 distinct training objects and the known lenses.
- **Result:** 0 matches. The nearest pair is 45.0″ apart. No amendment is needed.
- **Why zero:** the 200 px cell overlap does exist in the catalogues (for example 20 objects at the 60y62/61y61 corner), but the host edge cut removes those objects from the prior_field pool, so neither side can sample them.
- **Disclosure:** B1's prior_field (the standardiser and the reference field-score distribution) includes the test cells' hosts as unlabelled field objects (61y61 1,207; 63y58 769; 61y59 663; 62y57 427). No held-out label, injection or lens truth enters it. It was fixed at B1, before any held-out record.

## Post-checkpoint record
(written after the held-out run; changes nothing above)

### R1. How the results were produced (12 Dec 2026)
- **Scored once, frozen.** The held-out set was scored once with the B3 model (`v3/results/v3_model_B3.json`, SHA-256 `9756a946…2319`, unchanged before and after every run). No refit, no threshold change, no member change.
- **Clean extraction.** Evaluation and the test gate ran from a clean `git archive` extraction of commit 8f8b5cb0, not from the shared working tree. test_v3.py: 7/7 PASS (log `S/v3work/test_v3_clean_8f8b5cb0.log`).
- **Inputs (SHA-256).**
  - Held-out records with signatures, 50 per cell: sigs_ho_054m53x61y59 `1f6b9560…`, 61y61 `8e86547b…`, 62y57 `aee3262d…`, 63y58 `482e9ddd…`.
  - Training: `ade2b521…`, `f5fb1c21…`. prior_frozen.json `2bf4e7f4…`. known_full.jsonl `e4380a98…`.
  - Outputs: `S/v3work/eval_heldout_B3_8f8b5cb0.json` (held-out) and `S/v3work/eval_final_B3_8f8b5cb0.json` (held-out + ECLIPSE).
- **B4 and overlap.** The B4 known-lens cross-match found 0 held-out null hosts within 3″ of a catalogued lens, so the FPR is unaffected. The overlap check on all 200 held-out records found 0 training objects within 1″.

### R2. Held-out false-positive rate (200 null hosts in 61y59, 61y61, 62y57, 63y58; no injections in held-out cells by design)
At the frozen threshold (calibrated score 2.6142, stack):

| Population | v3 passed | Rate | 95% Clopper-Pearson CI |
|---|---|---|---|
| Pooled | 3/200 | 1.5% | 0.31%–4.32% |
| Prior-top-25% nulls (null_top) | 3/120 | 2.5% | 0.52%–7.13% |
| All-host nulls (null_all) | 0/80 | 0% | 0–4.51% |

- v3 confirmed (detected and v2.2 confirmed): 0/200, 95% upper limit 1.49%.
- Comparators on the same hosts: v1 1 of 146 hosts where v1 ran; v2.2 at T 1000 detected 38/200 (19%), confirmed 6/200 (3%).
- P(lens) values apply to the sampled held-out hosts only, not to every field host.

### R3. False-positive diagnostics (the three held-out nulls above threshold)
These are non-lens sample hosts that the frozen model passed. They are **false-positive diagnostics, not candidates**.

| Host | F146 | v3 score | P(lens) calib / at prevalence 1e-3 | Notes |
|---|---|---|---|---|
| 054m53x63y58_66 | 19.26 | 2.907 | 0.948 / 0.0086 | gated; v2 stability 0.8; ensemble ΔBIC 8077; S2 6.5; S4 at cap (50) |
| 054m53x61y61_144 | 20.71 | 2.748 | 0.940 / 0.0073 | gated; stability 1.0; ΔBIC 239; S2 6.4; S4 40.7; colour +10.5 |
| 054m53x62y57_96 | 20.25 | 2.719 | 0.938 / 0.0071 | not gated; S2 3.3; S4 and colour both at cap (50) |

Two of the three reach the threshold with capped feature values (S4 or colour at 50), which points to the capped features as a false-positive route.

### R4. Recall
- **Real-like injections:** the held-out cells carry no injections, so the only recall measurement is the B3 training eval third. Real-like recall at the frozen threshold is **0/16**, with host-bootstrap CI [0, 0] in every θE bin (0.0–0.6 0/3, 0.6–0.8 0/4, 0.8–1.2 0/5, 1.2–2.5 0/4). Grid recall is 1/56.
- **ECLIPSE known lenses** (known_v3 full run, with signatures):
  - v3 detected **0/7** scorable lenses (95% CI 0–41.0%); grades A+B **0/5** (0–52.2%). v3 confirmed 0/7.
  - Comparators, A+B: v1 2/5 (L003345, L011565); v2.2 detected 1/5, confirmed 2/5.
  - Not scorable (2, grade B): L009995, edge (no 12″ box plus 10 px inside any cell; margin 108 px); L004229, gap (no F146 catalogue row within 1″).
  - Highest v3 score: L013749 (A) 1.97, below 2.61. The two lenses on full local coadds with the cell's empirical PSF, L003345 and L012487, score 0.98 and 1.44.
  - **Domain caveat:** the other 5 scored lenses are ranged-read cutouts scored with a borrowed PSF (the median of the cached cells' empirical PSFs), not their own cell's. The 0/7 holds either way.

### R5. Rule BEAT: v3 does not beat v1
- (a) McNemar on the training eval third: v3-only 0, v1-only 2. Fails.
- (b) Held-out FPR upper limit 4.32%, above the 2.5% bar. Fails.
- (c) ECLIPSE: 0 A+B lenses detected and in the prior's top 25%. Fails.
- **Verdict: no.** v3 does not beat v1 as a field scorer, and its real-like recall at the frozen threshold is 0/16.

### R6. Runtime per held-out host (Windows laptop, 1 thread, machine contended)
Mean 237 s, p90 513 s: stage-1 v2 fit 84 s, ports 12 s, colour 0.4 s, D7 ensemble 140 s on the 40.5% of hosts that are gated.

### R7. Field flags scored with the frozen model (12 Dec 2026, 07:09–08:29 UTC)
- **Inputs.**
  - ranked_v22 snapshot taken at 07:09: shard A SHA-256 `234e40e9…` (193 lines), shard B `05db036c…` (173 lines); 357 unique keys of about 464 expected when ranked_v22 finishes.
  - Pixels for every scored flag came from the coadd-free flag cache (`<WORKDIR>\v3_flag_inputs\`, SHA256SUMS `84f6ccd2…`). Each cell's cache was equivalence-checked against its full coadds before the coadds were deleted.
  - D7 ensemble outputs were reused from ranked_v22, not refitted.
  - Run from the clean extraction of 8f8b5cb0, one worker, 1 thread. Output `S/v3work/field_v3.jsonl` (SHA-256 `b10d8308…`).
- **Routing (B4 split_field).**
  - At the 07:09 snapshot: 356 typed "flag", 1 typed "known lens (catalogued)": 054m53x59y62_46 = EUCL-DR1-L011565 at 0.022″. That one is a PSF-fallback flag and is not scored.
  - 0 known-lens controls in this snapshot; the L013749 stub is not in it.
- **NOT SCORED (304): outside the v3 calibration domain, not negatives.**
  - 301 PSF-fallback flags: their cells' empirical PSFs and err maps were not available, so ranked_v22 scored them with a Gaussian at the cell's recorded FWHM and default noise. v3 was calibrated on empirical-PSF full-coadd pixels only.
  - 2 NPZ flags: no err map.
  - 1, 054m53x58y60_35: ranked_v22 labels it "cell empirical PSF", but the cell's CellContext PSF is Gaussian in every band (5 stars). The label is wrong.
  - These 304 carry no v3 result: they are neither passes nor fails.
- **Scored: 53 empirical-PSF flags in 6 cells** (61y55 10, 59y61 10, 59y66 9, 59y63 9, 60y59 8, 57y66 7).
  - **1 of 53 passes the frozen threshold:** 054m53x60y59_55, field rank 211 on the 07:09 snapshot (240 on the final one).
    - Score 3.047. P(lens) 0.955 at the calib class balance, 0.0099 at prevalence 1e-3. F146 18.84, prior top 2.8%.
    - Not gated: v2 stability 0, no D7 ensemble. Stage-1 ΔBIC 406, θE 0.84″. v1 passes (S/N 6.5).
    - Colour channel 18.9; S4 39.9; S2 0.1.
    - It must be read with the measured operating characteristics: held-out false-pass rate 1.5% (95% CI 0.31–4.32%); real-like injection recall at this threshold 0/16; ECLIPSE recall 0/7; v3 does not beat v1.
    - At 1.5% false passes, about 0.8 false passes are expected among 53 flags, so one pass is consistent with chance. It is a flag for expert inspection only, **not a detection or discovery claim**.
  - **52 do not pass.**
    - Score quartiles: min −5.01, 25% −2.31, median −0.41, 75% 1.25, max 3.05.
    - Next highest: 61y55_83 (rank 3) 2.372, 59y61_83 (219) 2.361, 59y61_55 (55) 2.169.
    - 30 of 53 were gated, all with v2 stability > 0.5.
- **Cost.** Mean 89 s per flag (median 95, max 130), cache load negligible.
- **Final snapshot (ranked_v22 finished 10:07 UTC).**
  - Shard A SHA-256 `61992ed5…` (204 lines), shard B `bf5d12be…` (212 lines): **407 unique keys**, not the roughly 464 estimated earlier.
  - Of the 50 keys added since the 07:09 snapshot, all 50 are PSF-fallback, so none needed scoring and none was scored. The resume run (same frozen B3, model hash unchanged) only wrote their NOT SCORED lines.
  - Every record was then re-ranked on the final snapshot. Scores were not touched.
  - Output: `S/v3work/field_v3_final.jsonl` (SHA-256 `6e3ff455…`); re-ranked copy `S/v3work/field_v3_final_ranked.jsonl`.
- **Final field-flag counts (407 keys).**
  - 406 typed "flag", 1 typed "known lens (catalogued)" (L011565, not scored), 0 controls, 0 without a position.
  - **NOT SCORED: 354, outside the calibration domain, not negatives:** 351 PSF-fallback, 2 NPZ with no err map, 1 Gaussian-PSF cell (58y60_35).
  - **Scored: 53. Passing: 1**, 054m53x60y59_55, now field rank 240 of the 406 new candidates. The rank changed from 211 only because 50 keys were added. As above, it is for expert inspection only, not a detection claim.
  - On the final ranking, 61y55_83 keeps field rank 3.
