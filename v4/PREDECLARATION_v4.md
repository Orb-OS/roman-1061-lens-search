# Detector v4 predeclaration (instructed by Ops)

Written 11 Dec 2026, about 23:25 UTC (commit 00764aa8), by the lens lead, before any v4 data, feature, model or record exists.
v3 (v3/PREDECLARATION_v3.md, frozen model 6f52d3e4) is run and reported exactly as predeclared; v4 changes nothing in v3.

**Why v4.** v3's B3 training evaluation (6f52d3e4) gave stack AUC 0.90 fit, 0.70 calib, 0.63 eval, and real-like recall 0/16 at the 2% non-lens point: the stack overfits, and its calib null set (34) was too small for a 2% threshold to mean anything other than "above every null".

## A. Fixed before any v4 data

**A1. Members (exactly these; nothing else may be added after this commit).**
1. `cnn_logit`: the CNN from mac/CNN_TRAIN_NOTES.md (pretrained on simulations with real empirical PSFs and the thetaE prior; fine-tuned on hard negatives, spiral and blend flags up-weighted as that file states). Score is the mean logit over the 8 dihedral views.
2. `s2`: S2 tangential ridge (v3/signatures, frozen at d962b390).
3. `s4`: S4 H0 persistence (same).
4. `v2_med`: v2.2 D7 multi-start median dBIC, transformed sign(x)·log10(1+|x|); hosts not gated by T_GATE get 0.
S5, S7, single-start v2 features, v1 and v3 colour features are excluded.

**A2. Stacker.** L2-regularised logistic regression on the 4 standardised members, balanced classes. lambda is chosen from {0.1, 1, 10, 100} by 5-fold cross-validation grouped by host on the fit rows only, picking the largest lambda within 1 SE of the best mean log-loss (lower capacity). Baseline: the CNN logit alone, Platt-calibrated. The stacker is used only if its calib-set log-loss beats the baseline; otherwise v4 = CNN alone. Both are reported.

**A3. Rows and splits (cells).**
- Frozen test cells 61y59, 61y61, 62y57, 63y58: never enter CNN training, hard negatives, stacker fit or calibration.
- The CNN's own train cells (mac/CNN_TRAIN_NOTES.md) never supply stacker rows, because the CNN has seen their hosts.
- Stacker rows come from all other local cells, including the CNN validation cells (61y55, 62y63) and cells returned by the max-use job. Each row is a real host (null) or the same host with an injection rendered by inject_v3 (real-like thetaE draws, new seed 20261212).
- Split by host into fit (2/3) and calib (1/3). Minimum 300 calib nulls; if fewer exist when the data is assembled, the stacker is not frozen and v4 is reported as not ready.

**A4. Calibration and operating point.**
- Platt scaling on calib. Threshold: the 98th percentile of calib-null calibrated scores (2% non-lens rate), set on calib only.
- **Primary stratum:** all real-like injections. **Secondary stratum (stated now):** bright arcs, lensed-source F146 <= 22.0 or thetaE >= 1.0". Recall is reported separately for each, at the same single threshold; there is no second threshold.

**A5. Held-out evaluation (once).** The four test cells, 50 hosts each (30 prior top-25% + 20 all, same rule as v3), each also injected with 2 real-like draws plus 2 bright-stratum draws (seed 20261213). Report: held-out non-lens rate with n and Clopper-Pearson 95% CI; recall per stratum and per real-like thetaE bin with host-bootstrap CIs; the 7 known lenses' P(lens); AUC with host-bootstrap CI.

**A6. Field.** After A5, every field flag is scored with the frozen model and threshold; the list is ranked by P(lens). No refit, no threshold change.

**A7. Freeze and deadline.** v4 is frozen by a commit containing the model file and its SHA-256 before any A5 record exists. If v4 is not frozen and evaluated by Sunday 13 Dec 2026 18:00 (Europe/London), Monday's pack lists v4 as future work and reports v3 only.

**A8. Success rules (stated now).** v4 "clears" for a candidate claim only if: held-out non-lens rate upper CI <= 5%; bright-stratum recall lower CI > 0; and the candidate itself is above threshold and survives the FIRST_SEND_BAR veto rules. Any other outcome is reported as measured, with no discovery claim.

**A9. Amendment, cell-overlap leakage (12 Dec 2026, about 02:05 UTC; instructed by Ops).** This was written before any CNN or v4 score exists.

Neighbouring skycells overlap by 200 px, so a test-cell object can also appear in a training cell. CNN review 2 measured this on the staged data, matching within 1″ on sky position: 46 train sim hosts and 2 of the 384 hard negatives used are the same objects as test-cell hosts. Script: scratchpad rv_overlap.py, to be committed with the A5 record.

The rules:
- Before any A5 metric is computed, every test-cell host within 1″ of any object used in training (CNN pretrain, finetune or hard negatives; v4 stacker fit or calib rows) is removed from the held-out set.
- The removed keys and their count are recorded with the A5 result.
- The same exclusion applies to the CNN's own test-cell metrics.
- The 7 known lenses are unaffected: none is in train, val or hardneg.

## B. Filled after A
(B1 data assembled with counts and hashes; B2 CNN checkpoint hash; B3 stacker fit and frozen model; post-checkpoint record after A5.)
