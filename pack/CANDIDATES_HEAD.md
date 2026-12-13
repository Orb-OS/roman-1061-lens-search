# Roman programme 1061 (Abell 3128) lens search: hosts for expert inspection (13 Dec 2026)

## An open invitation

We are sharing this work as it stands, as an invitation to collaborate rather than as a result. It holds three things:
- **the method and open code**, with the principal tests predeclared and every later amendment documented;
- **the honest negatives**: four approaches we built and measured that did not work, with the reasons;
- **a short list of hosts for expert eyes.**

We have taken it as far as our time and resources allow. If any part is useful to your team (the code, the negatives or the list), please build on it.

**What we would most value your view on:**
1. Whether any top-20 host looks like a lens to an expert eye, especially empirical #1 and fallback #4.
2. What would make a search sensitive below an Einstein radius (θE) of about 1″ in Roman commissioning data, where our model fitting and grading were weak.
3. Where our method is wrong or weak, especially the modified ΔBIC ranking statistic and how its threshold was set.
4. Whether our untested hypothesis about the CNN's contaminant class (see "CNN cross-check") matches your experience.

**No discovery claim.** None of the objects below is claimed as a lens. The two top-20 lists are the hosts our lens-model ranking scores highest. Most of these hosts have small Einstein radii (θE), where our model fitting and blind grading had poor sensitivity, so the lists show where an expert's eye is best spent, not what is real.

## What was searched

- **Field and hosts.** All 118 Level-3 skycells of the programme 1061 mosaic, in five filters. Hosts are extended F146 sources with Kron AB magnitude 15 to 22: 36,256 host records, 33,887 of them searchable. These counts are from the independent review's reproduction.
- **Stage 1 (v1).** A host-subtracted residual search. It raised 651 flags in 106 cells. This list is canonical: all 651 flag IDs are accounted for.
- **Stage 2 (v2.2).** A lens-model fit to the flags. 641 of the 651 records have a numerical score; that count includes one screened record whose score is zero.
- **The merged view.** One record per object per point-spread-function (PSF) class gives **634 unique objects**:
  - 112 empirical-PSF objects, 107 of them with a v2.2 score;
  - 525 fallback-PSF objects;
  - 4 not scored;
  - 2 recovered catalogued lenses.
  - 632 of the 634 objects have a numerical score somewhere in the merged view.
  - 7 objects are in both PSF classes. Of 17 same-object pairs, 8 collapse to one record and 9 keep both records.
- **Threshold exceedance.** At or above the frozen threshold T = 5000: 4 empirical and 24 fallback ranking statistics.
  - Of these, 4 and 22 are gated. 3 and 22 also meet the full detection geometry: gated, five-fit median at or above T, multiply imaged and ensemble tangential test not FAIL.
  - The 4 empirical objects all have θE of 0.57″ or less.
  - Exceeding T is not a detection claim (see "How to read").

## How to read the tables

- **Two lists, never merged.** Empirical-PSF scores are the main list. Fallback-PSF scores (a Gaussian at the cell's measured width) are indicative only and cannot be compared with them.
- **The ranking statistic** is a modified ΔBIC, the Bayesian information criterion difference between a lens model and a two-blob blend. Its formula is in METHOD.md section 3.
  - For hosts that pass the v2.2 gate it is the median over five jittered fits.
  - Otherwise it is the single-start value. Fallback #5 is an example.
  - The "range over 5 fits" column shows how far the five fits disagree. Some disagree widely, for example empirical #4 (266 to 5973).
- **It ranks; it does not detect.** T = 5000 was set on 120 training non-lens records (118 distinct hosts): 3 exceeded it and 2 met the detection rule. At T, the catalogued lens L003345 exceeded it at 0 of 9 centre offsets, although it met the separate confirmation rule at 8 of 9.
- **θE is the Einstein radius of the fitted lens model**, conditional on that model being right. Its range over the five fits is shown. Some hosts' θE moves a lot between starts: empirical #14 ranges from 0.95″ to 2.14″; fallback #18 ranges from 0.45″ to 3.26″.
- **Small θE.** Model fitting and blind grading have poor sensitivity below about 1″, but there is no hard floor.
  - In one blind test, six AI graders looked at 7 planted or catalogued lenses. On standard cards they recovered 0 of 18 gradings below 0.9″ (3 objects, one of them a catalogue control) and 16 of 24 at 0.97″ and above.
  - On richer cards the same pool gave 3 of 18 below 0.9″ and 10 of 24 at 0.97″ and above. False positives were 0 of 84 on both card types.
  - Both runs are small.
  - In simulation the CNN cross-check did better: recall below θE 0.6″ was 74% (A) and 69% (B) at a 1% false-positive rate, on simulated validation lenses only (n = 384).
- **Counter-image.** "MERGED" means the model's counter-image falls on the host or the arc and cannot be tested separately. Its likelihood ratio then does not test a separate image. It is usually 0 by construction (not a measured null), but not always: fallback #18 shows 2309.
- **Route.** Empirical rows marked "NPZ + cached PSF" were scored from stored cutouts with the cell's cached PSF and an error plane estimated from the cutout.
  - Their equivalence to the full-coadd route is UNVERIFIED. They also rank higher on average: 5 of 12 reach the top 20, against 15 of the other 100 empirical records.
  - One of them, empirical #1, has a full-coadd score from an earlier run (8077 against 9094).
- **v2 split.** "Training cell" and "held-out cell" mark cells that v2 used for development or held-out testing. Whether any v2 tuning choice saw held-out flags there is UNVERIFIED.
- **v3 score.** A feature, not a probability. v3 failed its own tests (see "What did not work"). It passes at 2.61. It ran only on the r2 empirical records, so supplement rows show "not in v3 run".
- **CNN columns.** Cross-checks from two convolutional neural networks (CNNs): A is pretrained, B is fine-tuned. The choice between A and B is post hoc, made on 7 catalogued lens candidates and not validated.
  - **Training overlap.** Many hosts in these lists were in the CNNs' training data. The "seen by CNN" column marks them, matched by sky position across overlapping skycells and shown whether or not the row was scored. Of the 104 empirical objects in the CNN field, 65 were pretraining hosts (52 train, 13 validation) and 57 were hard negatives in B's contaminant class. 71 were seen by at least one model. 14 of the fallback top 20 were hard negatives in B's training.
  - **Scores across skycells.** 8 fallback rows are CNN field objects scored under a neighbouring skycell's ID. Their scores are shown with that ID.
  - **p_lens is on a balanced scale,** not the probability that an object is a lens.
  - **No empirical top-20 row reaches p_lens 0.5** under either model. The highest are 0.323 (A) and 0.082 (B).
  - **Agreement with the v2.2 statistic.**
    - On the 100 empirical objects with both scores, the CNN does not track the v2.2 statistic: Spearman +0.054 for A and −0.098 for B.
    - On hosts each model never saw, it is −0.166 for A (n = 38) and −0.083 for B (n = 33).
- **Catalogue status.**
  - No row is within 30″ of any SIMBAD object typed as a lens or any ECLIPSE entry in the footprint. That check covers every positioned row, the 13 Dec supplement included.
  - NED and the DES and Legacy lens tables were checked only for the 11 Dec flags.
  - VizieR returned 404 and is UNVERIFIED.
  - None of this shows that an object is new. It only shows that it is not in those lists.

## Recovered catalogued lens candidates (not candidates of ours)

ECLIPSE is the expert-graded strong-lens candidate catalogue from Euclid Data Release 1 (Zenodo 19654904). It lists 9 candidates in our footprint: grades A 2, B 5 and C 2.
- **EUCL-DR1-L011565** (grade B), host 054m53x59y62_46. Flagged by v1 and scored by v2.2 with the fallback PSF, but not gated (single-start statistic 618, θE 0.42″). This is recall by the flagging stage only.
- **EUCL-DR1-L003345** (grade A), host 054m53x63y64_212, matched at 0.047″. It is v2's own development control, in training cell x63y64, so it gives **no independent recall**.
- **Not scorable:** L004229 (grade B) sits in a catalogue gap; L009995 (grade B) is at a cell edge. The other 7 are scorable, 2 of them grade C.

## Rows to read with care

- **Empirical #1, 054m53x63y58_66 (statistic 9094).** v3's held-out test drew this host as a non-lens null and v3 passed it (score 2.907). So it already appears as one of v3's three false-positive diagnostics.
  - On the full coadd its v2.2 median was 8077. The 9094 here comes from the cached route.
  - θE is 0.28″ and the colour test fails.
  - Its true nature is unknown. It is shown at its rank and not promoted.
- **Fallback #4, 054m53x58y56_21 (statistic 7281, θE 1.19″).**
  - Residual mining (B1) ranks it 2 of 67 in its cohort, but with a B1 score of 1160 against B1's threshold of 7911. B1 and v2.2 used the same cutout and Gaussian PSF, so they are not independent.
  - A predeclared refit with its own cell's empirical PSF gave a five-fit median of 6874 (all fits 5864 to 7189) and θE 1.203″. That refit also changed the noise model and the cutout size.
  - Its diagnostic v3 score is 1.668, below 2.61. The counter-image is merged and the colour is not testable.
  - It was picked for its high score. The score is stable under that refit; nothing more.
- **Fallback #5, 054m53x63y56_161.** Not gated (tangential FAIL), so 6875 is a single-start value. Not a candidate.
- **Fallback #33, 054m53x61y64_109** (not in the top 20). Its fit is unstable across machines: the single-start statistic is 5524 on one machine and −60 on the other.
- **054m53x60y59_55, the only v3 pass in the field run.** Empirical #70, not gated. It is in cell x60y59, outside the CNN field, so it has no CNN score.

