<div class="titlepage">
<div class="logo"><img src="img/orb-logo.png" alt="Orb."></div>
<div class="title">A full-field search for galaxy-scale strong lenses in NASA Roman programme 1061 (Abell 3128)</div>
<div class="sub">20 flagged targets from a defined search, for specialist analysis and validation</div>
<div class="meta">Orb<br>December 2026<br>Code, results and method: <a href="{{REPO_URL}}">{{REPO_URL}}</a><br>Contact: Joshua Boyd, Orb · <a href="mailto:josh@orb-events.co.uk">josh@orb-events.co.uk</a><br>Status: research findings shared as an open invitation to collaborate. No discovery claim.</div>
<div class="prov">Internal provenance (Orb's own repository, not public): results fixed at commit 90df1e8bbf277af7d1241fc3556209db1fe22823; report source at commit 24cf5ae24c3e7718445dcd8c29e7d142fc28940b.</div>
</div>

# Executive summary

**Aim.** We searched the public Level-3 (L3) coadds of NASA Roman Space Telescope programme 1061, the commissioning observations of the galaxy-cluster field Abell 3128, for galaxy-scale strong gravitational lenses. These are systems in which a foreground galaxy bends the light of a more distant galaxy into arcs, a ring or multiple images around itself.

**Extent.** We processed every L3 skycell of the programme: 118 skycells in five filters (590 coadds, 229.9 GB). Within them we selected 36,256 host-galaxy records, 33,887 of them far enough from edges and gaps to search.

**Pipeline.** Each host was modelled as a smooth galaxy and the model subtracted. Hosts with arc-like light left over were flagged by cuts fixed in advance: 651 flags in 106 skycells. Each flag was then fitted twice, once with a lens model and once with an ordinary two-blob blend. Flags were ranked by how much better the lens model fits. Hosts that passed a basic lensing gate were refitted from five starting positions and ranked by the median. Counter-image, colour, alignment and curvature tests were recorded alongside. Two additional cross-checks (a calibrated statistical ensemble and two convolutional neural networks [9 to 12]) and a catalogue cross-match were run against the lists but never used to re-rank them.

<div class="box">

**Outcome.** The search produced **20 flagged targets from a defined, reproducible search**: the top 20 of the main (empirical point-spread-function) list, Table 1 and Figure 2. They went through further testing, set out in Sections 4 and 5. **They now need specialist analysis and validation.** A second top 20, scored with an approximate point-spread function, is given as an indicative list (Table 2, Figure 3).

</div>

**Twenty is an inspection budget, not a significance cut.** We chose to put 20 targets forward. Only 4 of them reach the ranking threshold; 3 of those 4 also meet the full detection geometry (Section 4.2). Their counter-image and colour results, taken from Table 1, are:

Table: Table S1. Counter-image and colour results for the 20 flagged targets.
| Counter-image | Colour | Targets |
|---|---|---|
| PASS | FAIL | 5 (#1, #2, #4, #15, #16) |
| FAIL | PASS | 1 (#17) |
| FAIL | FAIL | 1 (#5) |
| MERGED | not testable | 13 |
| PASS | PASS | **0** |

No target passes both tests. A colour disagreement is a reason to look harder, not proof that an object is not a lens: the test compares fitted model images, whose flux ratios depend on the host subtraction and the PSF. "MERGED" is a label from the fitted model, not an observation of a counter-image (Section 4.3).

**No discovery claim.** We do not claim that any of these objects is a lens. All 20 have median fitted Einstein radii below 1″; some individual fits exceed this. That is the range where our model fitting and blind grading had poor sensitivity. One of them (#1) had already passed our calibrated ensemble when it was drawn as a non-lens test host. We describe honestly what did not work (Section 7).

**What we ask.** Section 10 sets out four open questions and the parts of the work where your view would help most.

<div class="pagebreak"></div>

# About Orb and the authors

**Orb.** Orb is a company with a background in live events and venture projects. It has an AI spin-out.

**The author.** Joshua Boyd, BSc (Hons) Biomedical Sciences, Liverpool John Moores University, is an independent researcher with experience engineering frontier artificial intelligence (AI) applications.

**How the work was done.** The analysis was carried out by AI agents working for Orb. Every result went through internal adversarial review by a separate AI model. That is internal review; it is not independent scientific validation, which is what this document asks for. The principal tests were written down before their test data were touched. Appendix G lists the AI models used at each stage and Appendix J summarises the review trail.

# Scientific aim and data

## What we were looking for

A galaxy-scale strong lens is a massive foreground galaxy whose gravity bends the light of a background galaxy into arcs, a ring or multiple images [7]. These appear at a characteristic angle around the lens, the Einstein radius θE. At the 0.055″ pixel scale of the Roman L3 coadds, θE of 1″ is about 18 pixels. We searched for this signature around individual galaxies across the whole field, not for lensing by the cluster as a whole.

## Why this field

Programme 1061 observed the Abell 3128 field during Roman's commissioning. Its L3 skycell coadds are public in the Mikulski Archive for Space Telescopes (MAST) [1, 3] in five filters, F062, F106, F146, F158 and F213. Each skycell has an F146 source catalogue. That makes it a practical first field in which to try a full-field, reproducible search. The data are commissioning data [2]: the point-spread function (PSF) and its wings varied. Most hosts had no empirical PSF, which shapes several limits below.

## Data products

- **Coadds.** 118 skycells of 5000 × 5000 pixels at 0.055″ in each of the five filters, produced by calibration software 1.2.0: 590 coadds, 229.9 GB. Files were fetched one at a time with byte-count checks and SHA-256 receipts.
- **Catalogues.** The F146 source catalogue of each skycell, used to select hosts.
- **Known candidates.** ECLIPSE, the expert-graded strong-lens candidate catalogue from Euclid Data Release 1 [4, 5], lists 9 candidates in the footprint (grades A 2, B 5 and C 2). We used them as controls and for checking recall.

# Method

:::pipeline

## Step 1: flagging with a residual search (v1)

- **Hosts.** Extended F146 sources with Kron AB magnitude 15 to 22: 36,256 host records, 33,887 searchable.
- **Smooth model.** For each host we stacked F106, F146 and F158, then fitted each one-pixel ring out to 4″ with a robust sum of azimuthal harmonics (m = 0, 2, 4, 6 and 8), clipping bright outliers so that arcs are left behind. The model is subtracted.
- **Arc-like residuals.** The residual is smoothed with the PSF and divided by its own noise. Segments above a signal-to-noise of 2 between 0.35″ and 3.2″ from the centre are measured for brightness, radius, width, azimuthal extent, tangential alignment, curvature and a counter-image, then in each band.
- **Cuts fixed in advance.** The cuts were chosen by a rule written down before any feature was seen: the most complete combination with a false-flag rate of 2% or less. They were calibrated on random sky positions and on simulated lenses injected into real hosts. The adopted cuts give a null flag rate of 1.58% on 1,200 calibration positions.
- **Result.** 651 flags in 106 skycells. This flagging stage is a wide net. On held-out skycells it recovered 21.4% of simulated lenses (391 of 1,824) averaged over θE 0.8″ to 2.5″ and AB 21 to 23, but only 7.5% (34 of 456) at θE 0.5″ over the same brightness range (Table 4, Section 7). Its false-alarm rate on random sky positions was 1.9% (30 of 1,600); the rate at positions centred on galaxies has not been measured.

## Step 2: lens-model scoring (v2.2)

- **Two models per flag.** The lens model is a singular isothermal ellipsoid with external shear, lensing an elliptical background source, plus one compact nuisance blob, all fitted jointly with a two-component host. The alternative is the same host with two compact blobs and no lensing. The lens model uses the singular isothermal ellipsoid deflection in the form of Keeton [6].
- **The ranking statistic** is a modified ΔBIC, a Bayesian information criterion difference. In plain terms it measures how much better the lens model fits than the blend, after scaling by how badly the blend fits (which reduces the score's sensitivity to poor fits of bright structure) and after a penalty for the lens model's extra parameters. The formula is in Appendix B.
- **Gate.** A host is gated if the fit is eligible and unscreened, the statistic is positive, the fitted model is classed as multiply imaged and the tangential alignment test does not fail. "Multiply imaged" is a classification of the fitted model, not proof of multiple images: it is met by two or more model images, or by a single model image spanning 120° or more (with at least 90° seen in the data). It is a morphological proxy.
- **Five fits.** Gated hosts are refitted from five jittered centre positions. The ranking value is their median. Other hosts keep their single-start value. The tables show the spread of the five fits, which is wide for some hosts.
- **Threshold.** A threshold T = 5000 was set on 120 training non-lens records (118 distinct hosts): 3 exceeded it and 2 met the detection rule. The catalogued lens L003345 then exceeded T at 0 of 9 centre offsets, although it met a separate confirmation rule at 8 of 9. **So the statistic ranks; it does not detect.** Exceeding T is reported, not used as a claim.
- **PSF.** Where a skycell had enough unsaturated stars we built an empirical PSF. Elsewhere we used a Gaussian at the skycell's recorded width. The two sets of scores are not comparable, so they form two separate lists.

## Step 3: tests recorded with each score

- **Counter-image.** A graded log-likelihood ratio for the counter-image the lens model predicts. "MERGED" means the fitted model's images merge into one arc spanning 120° or more, so a counter-image cannot be tested separately. It is a classification of the fitted model; it does not show that a counter-image overlaps the host.
- **Colour.** Whether the lensed images have the same colour as each other, as images of one background source should (Section 4.4 gives the bands and the rule).
- **Tangential alignment and curvature.** Whether the residual light is stretched around the host and curved as a lensed arc would be.
- **A send bar we tested and rejected as evidence.** Combining the counter-image check with a rival-model check falsely passed about 1 in 8 non-lenses and 1 in 7 simulated blends (Section 7). A pass is therefore not evidence of a lens on its own.

## Colour and multi-band information

The search used all five filters, not greyscale images alone. Colour entered at four points.

1. **Flagging (v1).** Each candidate arc segment was measured in each of the five bands. A segment was flagged only if it reached a signal-to-noise of 3 in at least 2 bands, so a flag is never a single-band artefact.
2. **Colour-consistency test (v2.2).** Images of one background source should share its colour. Among the model images detected at a signal-to-noise of 5 or more, the test takes the first as the reference and compares each of the others with it, using flux ratios in two colours, F062/F146 and F106/F213. It fails if any difference exceeds 3σ. With fewer than two such images it is "not testable". This is the colour column in the tables.
3. **Arc against host colour (v2.2, recorded only).** The colour of the primary image relative to the host light in the same aperture, in the same two colours. It is stored with each record but is not a gate.
4. **Cross-band coherence (exploratory, dropped).** A pixel-level measure of whether residual structure is coherent across bands scored below chance (Section 8): host-model errors are coherent across bands too.

The CNN cross-check reads all five bands. The colour panels in Figures 2 and 3 are three-band composites (red F158, green F106, blue F062). The residual panels are greyscale because they show the detection image, the inverse-variance stack of F106, F146 and F158, which is the image the flagging stage searched.

## Step 4: cross-checks

- **v3 calibrated ensemble.** A logistic model combining the v2.2 features, a rival-model indicator and two pixel-level arc measures, calibrated on simulated injections. It failed its own predeclared tests (Section 7) and is reported as a feature only.
- **Convolutional neural networks (CNNs).** A CNN is an image classifier that learns patterns directly from pixels. Ours reads five-band cutouts. Model A was pretrained on 40,382 training and 4,047 validation cutouts of simulated lenses and non-lenses rendered onto real hosts from this field. Model B is A fine-tuned with an extra "contaminant" class trained on real non-lens hosts from this field. Both scored the same 10,102 objects in 17 skycells. Many hosts in our lists were in their training data; the tables mark them. The choice between A and B was made after seeing results on 7 catalogued candidates and is not validated.
- **Catalogue cross-match.** Every positioned row was checked against SIMBAD objects typed as lenses and against ECLIPSE. None lies within 30″ of either. This shows only that the objects are not in those lists, not that they are new.

## Step 5: review and predeclaration

The principal tests of each stage were written down before their test data were touched. Every later amendment is documented in the same files. Every result then went through internal adversarial review by a separate AI model, which is not a substitute for independent scientific validation. The numbers here come from a pack that passed two review rounds and a final fix check; the tables are generated from hash-checked inputs.

# Results

## Why there are two lists

Every flag was scored with a model of the telescope's blurring, the point-spread function (PSF). Where a skycell had enough clean stars we measured that PSF directly: the **empirical-PSF list**, 112 objects. Elsewhere we had to assume a simple Gaussian of the right width: the **fallback list**, 525 objects. A score computed with an assumed PSF is not on the same scale as one computed with a measured PSF, so the two lists are never merged or compared. **The empirical-PSF list is the main result. Its top 20 are the 20 flagged targets.** The fallback list is indicative: its top 20 are shown because they may still be worth an expert look, not because they rank alongside the main list.

## The ranked lists

Of the 651 flag records, 641 have a numerical score (one of them a screened zero). Merging records of the same object within each PSF class gives 634 unique objects: 112 in the empirical list (107 with a score), 525 in the fallback list, 4 not scored and 2 recovered catalogued candidates. Those four groups add to 643 entries, not 634, because some objects are kept in more than one: of 17 same-object pairs, 8 collapse to one record and 9 keep both. Seven objects appear in both PSF classes. Empirical #5 and fallback #14, for example, are the same object. Figure 1b shows the flow. At or above T = 5000 there are 4 empirical and 24 fallback scores; 4 and 22 of them are gated.

:::flow

:::table-emp

:::table-fb

## Catalogued candidates recovered

- **EUCL-DR1-L011565** (grade B) was flagged by v1 and scored with the fallback PSF, but was not gated (statistic 618, θE 0.42″). This is recall by the flagging stage only.
- **EUCL-DR1-L003345** (grade A) is v2's own development control, so it gives no independent recall.
- Two candidates (L004229 and L009995) could not be scored, being in a catalogue gap and at a skycell edge.

## Rows to read with care

- **Empirical #1, 054m53x63y58_66.** Our v3 test drew this host as a non-lens null; v3 passed it. It is one of v3's three false-positive diagnostics. Its fitted θE is 0.28″ and the colour test fails. Its true nature is unknown.
- **Fallback #4, 054m53x58y56_21.** A refit with its own skycell's empirical PSF gave a median of 6874 (all five fits 5864 to 7189) and θE 1.203″. That refit also changed the noise model and the cutout size. Nothing more is claimed. Residual mining (B1, Section 7) used the same cutout and Gaussian PSF as the original v2.2 score, not the refit, so it is not independent evidence.
- **Fallback #5, 054m53x63y56_161.** Not gated (tangential test failed), so its 6875 is a single-start value.
- **Scoring route.** Five of the empirical top 20 were scored from stored cutouts with a cached PSF. Their equivalence to the full-coadd route is unverified. Empirical #1 scored 8077 on the full coadd and 9094 on this route.

# Images of the targets

Each target is shown as a pair of panels, cropped to the central 6″. **Left:** a colour composite (red F158, green F106, blue F062). **Right:** the residual after subtracting a smooth model of the host. Both carry the same marks, drawn from the stored records:

- **white cross:** the catalogue centre of the host;
- **dashed amber line:** a radial line from the centre through the residual segment that triggered the flag;
- **cyan trace and small circle:** that segment, drawn as an arc at its measured radius over its measured azimuthal extent, with a 0.3″ circle on its midpoint. The search records keep the segment's measurements but not its pixel outline, so the arc is constructed from them, not traced around the pixels;
- **dotted white circle:** a radius guide at the Einstein radius θE fitted by the lens model, around the fitted lens centre;
- **compass (top right):** north and east, drawn from each stamp's own skycell World Coordinate System (WCS). Every stamp is shown north up and east left: the skycell grid's rows are flipped for display. The measured directions of all 40 stamps lie within 1.4° of that (`pack/report/img/ORIENT.md`, from `pack/report/check_orientation.py`).

The style follows our earliest exploratory figures (Appendix H shows one). The line under each pair says what was detected and where, in the image's own frame ("o'clock" positions, with 12 o'clock at the top of the stamp, which is north). The span in each caption is the measured azimuthal extent of the segment; a span of 180° or more is not by itself evidence of a ring. The fitted counter-image position is not stored, so it is not drawn; the counter-image result is in Tables 1 and 2. These images involve no new analysis or scoring. Several hosts show structure, such as double nuclei or spiral arms, that a lens model can mistake for lensed light; telling the two apart is part of what we ask of you. The marks can cover faint structure, so please compare each pair with its unmarked version in Appendix I (Figures I1 and I2).

:::annot-emp

:::annot-fb

# What did not work

These are results, kept in deliberately. Each had its principal tests predeclared, with any amendments documented.

Table: Table 3. Approaches that were tested and did not work.
| Approach | What it tried | Outcome |
|---|---|---|
| v3 calibrated ensemble | Lens score calibrated on simulated injections | False passes on 3 of 200 null records (1.5%, 95% interval 0.31% to 4.32%); recall 0 of 16 on realistic simulated injections (training evaluation partition, the only one with injections); 0 of 7 catalogued candidates; does not beat v1 |
| Physics send bar | Counter-image plus rival-model check | Falsely passes 12% of non-lenses, 14% of simulated blends and 4% of simulated rings (n = 100 each) |
| B1 residual mining | Flag hosts whose leftover pixels the model cannot explain | False-flag rate held at 0.43%, but recall of bright simulated arcs was 0 of 249 |
| B2 population inference | Estimate the number of lenses without detecting any | Failed calibration (7.0% coverage against a 60% to 76% target) and its null test |

**The catalogued control.** On L003345 the original physical tests failed (only colour passed), the amended counter-image and rival-model checks passed at 8 of 9 offsets, v2.2 detection at T was 0 of 9 and the confirmation rule was 8 of 9.

**Small Einstein radii.** Table 4 gives the flagging stage's recovery of simulated lenses on the held-out skycells, by θE and brightness. Recovery is lowest at small radii. Seven of the 20 targets (#1, #2, #3, #5, #8, #11 and #13) have fitted θE below 0.5″, the smallest radius tested.

Table: Table 4. Held-out injection recovery of the flagging stage, by Einstein radius and total source magnitude: lenses recovered of 152 at each setting (validation split, version v1).
| θE | AB 21 | AB 22 | AB 23 | AB 24 | AB 25 |
|---|---|---|---|---|---|
| 0.5″ | 18 | 10 | 6 | 1 | 0 |
| 0.8″ | 40 | 28 | 12 | 2 | 0 |
| 1.2″ | 65 | 38 | 31 | 9 | 0 |
| 1.8″ | 56 | 39 | 20 | 4 | 1 |
| 2.5″ | 34 | 22 | 6 | 0 | 0 |

In a blind test, six AI graders recovered 0 of 18 gradings of planted or catalogued lenses below 0.9″ (3 objects, each graded by all six) and 16 of 24 at 0.97″ and above. Richer cards gave 3 of 18 and 10 of 24. False positives were 0 of 84 both times. Both runs are small. In simulation the CNNs did better below 0.6″ (recall 74% for A and 69% for B at a 1% false-positive rate), on simulated validation lenses only.

**The CNN cross-check.** No empirical top-20 target reaches a CNN lens score of 0.5 (highest 0.323 for A, 0.082 for B, on a balanced scale). CNN scores do not track our ranking statistic: Spearman +0.054 (A) and −0.098 (B) over 100 objects; −0.166 (A, n = 38) and −0.083 (B, n = 33) over hosts each model never saw. The fine-tuned model moved 3 of the 7 catalogued candidates into its contaminant class. The CNN neither supports nor removes any target.

# Exploratory analyses

Alongside the main search we ran three approaches that go beyond a standard pipeline, each measured against predeclared tests. No novelty is claimed for any of them. A limited literature search covered topological data analysis and wavelet scattering only (its closest precursor was a polar-transform lens classifier [13]); no full novelty check has been done. Further ideas, which were not run, are in Appendix K.

## Residual mining (B1): run, measured negative

- **What it was.** Model every host and flag the hosts whose leftover pixels the model cannot explain, without assuming what a lens looks like.
- **What was run.** A threshold at the 99th percentile of 1,578 calibration hosts (7910.83), frozen before any held-out host was scored, then predeclared tests.
- **Result.** The false-flag rate held (6 of 1383 held-out hosts, 0.43%). Recall of bright simulated arcs was 0 of 249. The catalogued candidate L011565 ranked 16 of 67. The reason is measurable: the forward model absorbs bright arcs into its own components.

## Population inference without detection (B2): run, measured negative

- **What it was.** Estimate how many lenses the field holds from field-wide residual statistics, without detecting any single one.
- **What was run.** An estimator trained on mock fields built from real hosts in three training skycells and frozen, then evaluated on four other skycells against calibration and null tests set in advance.
- **Result.** It failed calibration (68% coverage of 7.0% against a 60% to 76% target) and its null test (at a true rate of zero, 60% of mocks excluded zero). The null rate drifts between skycells.

## Pixel-level arc signatures (S1 to S7): run, mixed

Seven signatures of arc-like structure, measured directly on the residual pixels, were developed on injections and then tested on a held-out subset disjoint from development (132 injections on 33 hosts against 68 nulls, with host-clustered intervals).

- **Structure-tensor ridges (S2, tangential ridge fraction).** Held-out area under the curve (AUC) 0.711 (95% interval 0.618 to 0.797). Kept as a v3 feature.
- **Persistent homology (S4, persistence of tangentially elongated components).** Held-out AUC 0.632 (0.529 to 0.730). Kept as a v3 feature. The ring-closing form (H1) never closes at these signal-to-noise levels and was dropped.
- **Source-plane collapse (S5, multi-segment).** Conditional. It barely correlates with v2 but is weak on injections. It cannot tell a single arc from a single blob.
- **Wavelet scattering classifier (S7).** Held-out AUC 0.729 (0.639 to 0.812), but it failed a predeclared host-leakage retest and is out of every claim.
- **Dropped.** Cross-band coherence (S3, AUC 0.44, below chance), image parity and a colour composite (S6), plus two shuffle and entropy measures (S1, S5).
- S2, S4 and S7 cannot be told apart on the held-out set.

# Limits

1. **No discovery claim.** The 20 targets are for expert inspection.
2. **The statistic ranks; it does not detect** (Section 4.2).
3. **Small θE.** Model fitting and blind grading are weak below about 1″; there is no hard floor.
4. **PSF.** 525 objects were scored with a Gaussian fallback PSF and are indicative only. v3 did not score them, which is not a rejection.
5. **Scoring route.** Five of the empirical top 20 used the cached-PSF cutout route, whose equivalence to the full coadd is unverified.
6. **Fit stability.** Some hosts' five fits disagree widely. On a second machine, 11 of 196 hosts changed the sign of their single-start statistic; Spearman agreement was 0.859 for the statistic and 0.894 for θE. Only 2 of the empirical top 20 were in that check (Appendix F).
7. **Catalogues.** Only SIMBAD lens types and ECLIPSE were checked for every row. NED and the DES and Legacy lens tables were checked for the 11 December flags only. VizieR could not be reached and is unverified.
8. **Training overlap in the CNN cross-check.** Of 104 empirical objects in the CNN field, 71 were in at least one model's training data, matched by position.
9. **Simulated recall.** Injections are analytic or simulated, from one model family; lens-finding challenges show how much recall depends on the test set [8]. Real-lens recall rests on 7 scorable catalogued candidates, so its intervals are wide. The 1.9% false-alarm rate is for random sky positions, not for positions on galaxies.
10. **Commissioning data.** The PSF and its wings varied. Most hosts had no empirical PSF. Appendix E sets out what the data allowed and what we did about each limit.

# Open questions and where we would most value your feedback

## Four open questions

1. Do any of the 20 targets look like lenses to an expert eye, especially empirical #1? Separately, outside the 20, does fallback #4 (a comparison target scored with an assumed PSF) look like one?
2. What would make a search sensitive below an Einstein radius of about 1″ in Roman commissioning data, where our model fitting and grading were weak?
3. Where is our method wrong or weak, especially the modified ΔBIC ranking statistic and how its threshold was set?
4. Our fine-tuned CNN's contaminant class was trained on real hosts from this field. We suspect, without having tested it, that it partly learned "real cutout against simulated cutout" rather than "not a lens". Does that match your experience?

## Proposed next experiment

Our earliest exploratory work (Appendix H) tested a feature by fixing a prediction in one exposure and measuring it in another. The broad search worked on coadds and did not carry that step forward. We propose restoring it for empirical #1 and, as a separate comparison target, fallback #4:

- reconstruct the PSF at exposure level, not from the coadd;
- subtract the host in each exposure separately;
- fix the predicted image positions from one exposure before measuring them in an independent exposure.

We would value guidance on doing each step well in Roman commissioning data. The worked example is EUCL-DR1-L012487 (Appendix H). There, a ridge path fixed in one F146 integration was recovered in a separate integration. The proposed follow-up was a resolved spectrum: a background redshift would justify further lens modelling, with multiple imaging still to be established.

## Parts that showed potential

These are questions, not claims. A limited literature search covered topological data analysis and wavelet scattering only; no full novelty check has been done, so some of these may already be standard practice.

- **The review protocol.** Is predeclaring every test and having a separate AI model review each result adversarially (internal review, not validation) a useful discipline for AI-assisted searches? What would make it credible to you?
- **Real against simulated.** Is it worth testing whether learned "contaminant" classes partly encode realness rather than lens-ness?
- **Per-cell null calibration of residual statistics.** B1 (residual mining) passed its false-flag test but failed on recall. B2 (population inference) failed partly because its null rate drifted between skycells. Is per-skycell null calibration of such residual statistics a sound direction?
- **Cross-telescope disagreement.** Would disagreement between predicted and observed appearances across telescopes be a useful signal for lens searches?
- **Pixel signatures.** Do structure-tensor ridges or persistent homology on residuals add anything to established lens-finding features?

If any part of this is useful to your team, the code, the negatives or the list, please build on it.

# References

Each entry was checked against its DOI, arXiv or web page on 13 December 2026.

1. Space Telescope Science Institute (2026). Roman Commissioning Datasets (WFI First Look observations, programme 1061, Abell 3128). Roman User Documentation. <https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets>
2. Space Telescope Science Institute (2026). Commissioning Data Considerations. Roman User Documentation. <https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/commissioning-data-considerations>
3. Mikulski Archive for Space Telescopes, Roman search interface, used to list and fetch the programme 1061 L3 products. <https://mast.stsci.edu/search/roman/api/v0.1/search>
4. Lines, N., Holloway, P., Nightingale, J., Nersesian, A. and the Euclid Consortium Strong Lensing Science Working Group (2026). Euclid DR1 Strong Lens Catalogue (ECLIPSE), version 1. Zenodo. doi:10.5281/zenodo.19654904
5. Euclid Collaboration: Lines, N. E. P., Holloway, P., Li, T., Collett, T. E., et al. (2026). Euclid Data Release 1 (DR1). Euclid Lens Identification Pipeline and Scientific Exploration (ECLIPSE) A: Strong lens catalogue overview. arXiv:2611.15883
6. Keeton, C. R. (2001). A catalog of mass models for gravitational lensing. arXiv:astro-ph/0102341
7. Treu, T. (2010). Strong lensing by galaxies. Annual Review of Astronomy and Astrophysics 48. arXiv:1003.5567
8. Metcalf, R. B., Meneghetti, M., Avestruz, C., Bellagamba, F., et al. (2019). The strong gravitational lens finding challenge. Astronomy & Astrophysics 625, A119. arXiv:1802.03609
9. Petrillo, C. E., Tortora, C., Chatterjee, S., Vernardos, G., et al. (2018). Testing convolutional neural networks for finding strong gravitational lenses in KiDS. arXiv:1807.04764
10. Cañameras, R., Schuldt, S., Shu, Y., Suyu, S. H., et al. (2021). HOLISMOKES. VI. New galaxy-scale strong lens candidates from the HSC-SSP imaging survey. Astronomy & Astrophysics 653, L6. arXiv:2107.07829
11. Jacobs, C., Collett, T., Glazebrook, K., Buckley-Geer, E., et al. (2019). An extended catalog of galaxy-galaxy strong gravitational lenses discovered in DES using convolutional neural networks. arXiv:1905.10522
12. Euclid Collaboration: Lines, N. E. P., Collett, T. E., Walmsley, M., Rojas, K., et al. (2025). Euclid Quick Data Release (Q1). The Strong Lensing Discovery Engine C: Finding lenses with machine learning. arXiv:2503.15326
13. Hartley, P., Flamary, R., Jackson, N., Tagore, A. S. and Metcalf, R. B. (2017). Support Vector Machine classification of strong gravitational lenses. arXiv:1705.08949
14. Nord, B., Buckley-Geer, E., Lin, H., Diehl, H. T., et al. (The DES Collaboration) (2016). Observation and confirmation of six strong-lensing systems in the Dark Energy Survey Science Verification data. The Astrophysical Journal 827, 51. arXiv:1512.03062

<div class="wide">
<h2 class="nonum pagebreak">Appendix A. Full technical tables</h2>

Columns: statistic and its range over five fits; θE and its range; counter-image result with log-likelihood ratio (LLR); colour and tangential tests; v3 score (passes at 2.61); CNN A and B scores (B also gives its contaminant probability); whether a CNN saw the host in training, matched by sky position; whether the skycell was one of v2's training or held-out cells; notes.

:::full-emp

:::full-fb

</div>

<h2 class="nonum">Appendix B. The ranking statistic</h2>

With χ² for each model, the effective pixel count n_eff, the parameter counts k (k_lens = 17, k_alt = 10) and the number of bands n_b:

<p><code>ν_alt = max(1, χ²_alt / max(1, n_eff − k_alt − 2 − 4 n_b))</code><br><code>S = (χ²_alt − χ²_lens) / ν_alt − (k_lens − k_alt) · ln(n_eff)</code></p>

A host is screened (S = 0) when its brightest residual segment is below a signal-to-noise of 5. Code: `v2/v2core.py`, function `process`.

<h2 class="nonum">Appendix C. Image handling</h2>

- **Format.** Each L3 coadd is an ASDF file holding the science image, its error array and its world coordinate system. Pixels are 0.055″ on a 5000 × 5000 skycell. We read them with asdf and roman_datamodels and record the calibration software version (1.2.0) for every file.
- **Detection image.** The inverse-variance stack of F106, F146 and F158, built pixel by pixel from the science and error arrays.
- **Cutouts.** v1 works on an 8″ square around each catalogue position. The stored cutouts used for v2.2 scoring and for the figures are 167 × 167 pixels (about 9.2″) in all five bands plus the stack.
- **PSF.** Where a skycell had at least 8 usable point-like stars per band (F146 AB 18 to 22, no neighbour within 2″) we built an empirical PSF from their stacked, recentred stamps. Elsewhere the fallback is a Gaussian at the skycell's measured full width at half maximum, per band. The two are never mixed in one list.
- **Noise and error planes.** v1 normalises its residual by the robust scatter of the smoothed residual away from the host. v2.2 uses the error arrays, with a correction for correlated noise and a small term proportional to the host light for host-model error. On the cached-PSF route the error plane was estimated from the cutout; for fallback scoring the noise defaults are unverified. Both are marked in the records.
- **Display.** The colour panels use an arcsinh stretch common to the three bands, set from the sky noise and the 99.7th percentile. The residual panels are linear, clipped at ±5 robust σ. The display host model is centred on the light peak near the stamp centre; this changes only the picture, not any score.

<h2 class="nonum">Appendix D. Residual and pixel statistics</h2>

- **Harmonic host model.** For each one-pixel ring out to 4″ we fit the ring's pixels with a sum of azimuthal harmonics m = 0, 2, 4, 6 and 8 (only m = 0 in the innermost two rings, up to m = 4 where a ring has fewer than 40 pixels). Positive outliers are clipped at 2.5σ above and 4σ below, iteratively. Coefficients are smoothed over three rings. Arcs and neighbours are left in the residual because they are clipped.
- **Signal-to-noise map.** The residual is smoothed with a Gaussian of the PSF's width and divided by its robust scatter outside 0.3″.
- **Segments.** Connected pixels above a signal-to-noise of 2, of at least 8 pixels, with a flux-weighted radius between 0.35″ and 3.2″. For each we record integrated and peak signal-to-noise, radius, radial width, azimuthal extent, tangential length, alignment, a straight-against-curved test and a counter-image wedge, then a forced measurement in each band.
- **Null calibration.** The cuts were set on 1,200 random sky positions processed the same way, together with simulated lenses injected into real hosts. The adopted cuts give a null flag rate of 1.58%.

<h2 class="nonum">Appendix E. What the data allowed and what we did</h2>

- **Commissioning PSF.** The PSF and its wings varied. We measured it per skycell where possible and kept PSF classes apart.
- **No empirical PSF for most hosts.** We scored those hosts with a Gaussian fallback, reported them as a separate indicative list and refitted one high-ranking host with its own skycell's PSF as a check.
- **L3 coadds only.** We did not use individual exposures. Every result is tied to the public coadds and their recorded versions.
- **No spectra or redshifts.** We cannot confirm a lens or measure its geometry. We used colour consistency and catalogue cross-matches instead. We say plainly that specialist follow-up is needed.
- **Few catalogued lenses in the field.** Real-lens recall rests on 7 scorable ECLIPSE candidates. We added injections and predeclared tests. We reported recall with its uncertainty.

<h2 class="nonum">Appendix F. Compute environment</h2>

Values come from the run records and version notes only. "Not recorded" means no record states the value.

Table: Table F1. Machines.
| | Windows laptop | Apple M2 Max Mac |
|---|---|---|
| Operating system | Windows, x86-64 (version not recorded) | macOS 26.6.2 |
| Processor | not recorded | Apple M2 Max, 12 CPU cores (8 performance, 4 efficiency) |
| GPU | not recorded | 30-core integrated GPU, used through PyTorch's Metal (MPS) backend |
| Memory | not recorded | 32 GB |
| Python | 3.12 (patch version not recorded) | CPython 3.12 (patch version not recorded) |
| Key packages | numpy, scipy, astropy, asdf, roman_datamodels; versions not recorded | staged for the job environment: numpy 2.4.5, scipy 1.18.1, astropy 8.0.3, asdf 6.0.0, roman_datamodels 1.2.0, torch 2.15.0 |

The Apple M2 Max Mac package versions are the pinned packages staged for its job environment; a per-run receipt of the versions actually loaded is not recorded for every job.

Table: Table F2. Which stage ran where.
| Stage | Machine |
|---|---|
| v1 flagging | Windows laptop; batches 1 to 4 also ran on the Apple M2 Max Mac |
| v2.2 lens-model scoring of the field lists | not recorded |
| v2.2 single-start scoring of a 198-host selection | Apple M2 Max Mac, then rescored on the Windows laptop as a cross-check |
| v3 ensemble, pixel signatures and B1 | Windows laptop |
| B2 | not recorded |
| CNN simulation rendering and offline tests | Windows laptop |
| CNN training and scoring | Apple M2 Max Mac (GPU, 32-bit floating point) |
| Tables, figures and this document | Windows laptop |

**Does it run the same on both?** The pipeline runs on both machines. Results are close but not bit-identical.

- **Identical where nothing is fitted.** The v1 search of the same 25 skycells on both machines gave the same 110 flags; all 108 stored cutouts compared were bitwise identical.
- **Close where a model is fitted.** The same v2.2 code (one pinned version) scored the same 196 hosts on both machines from a single starting point. The record of this cross-check (the `sel5_recompute` folder: a README and two data files) is held in Orb's archive outside git and is available on request. Agreement was Spearman 0.859 for the statistic and 0.894 for θE (median θE difference 0.000″); 70 of 196 statistics agreed to within 10⁻⁶. For 11 of 196 hosts the statistic changed sign, so the host passed the positive-statistic part of the gate on one machine only. The worst case went from 8470 to −1442.
- **Likely cause (not tested).** Floating-point and maths-library differences between x86 Windows and ARM macOS change the optimiser's path slightly. Because the lens fit is non-convex, a small difference can settle it in a different local minimum from the same start. That is why borderline single-start fits are where the machines disagree.
- **Effect on the 20 targets.** The cross-check covered a 198-host selection, not the ranked lists. Only 2 of the empirical top 20 were in it: #8 (054m53x62y63_217) scored 4593 on both machines; #10 (054m53x62y63_152) scored 4784 on the Apple M2 Max Mac against 4481 on the laptop, a difference smaller than its own five-fit range (3344 to 4846). Their single-start scores agreed closely across machines and neither changed sign or gate. This does not test the five-fit ranking, **and the other 18 have no second-machine result**, so we cannot say how they would move. None of the 11 hosts that changed sign is in either top 20.
- **Mitigation.** The lists rank gated hosts on the median of five fits from jittered starting points, not on one fit. The tables show the five-fit range so unstable hosts are visible. Fallback #33 (054m53x61y64_109) shows why: it scored 5524 on the Apple M2 Max Mac and −60 on the laptop from one start. In the field run its five fits ranged from −1491 to 4743 (median 4602). It is unstable on one machine too. Its table row should be read with that range in mind.

<h2 class="nonum">Appendix G. AI method: agents, models and reasoning effort</h2>

Taken from run records, review headers and command-line logs only. "Not recorded" means no record states it; we have not filled gaps from memory. For Claude agents the records name the model only (mostly through the commit trailer, which names the committing agent rather than every worker), not the surface or the reasoning effort. OpenAI models ran through the Codex command-line tool (`codex exec`, read-only sandbox), whose logs record model and effort.

Table: Table G1. Who did what, by stage. "Record" gives where each entry is stated: a file in the repository (files marked † are withheld from the public copy and available on request), an internal commit, or a command-line log held outside git (‡, available on request).
| Stage | Role | Model as recorded | Effort | Surface | Record |
|---|---|---|---|---|---|
| v1 flagging: design, build, cut calibration | builder | Claude Opus 5.5 | not recorded | not recorded | commit trailer, 26ff6590 |
| v2 and v2.2 scorer: build and scoring runs | builder | Claude Opus 5.5 | not recorded | not recorded | commit trailer, 5c5110f4 |
| v3 ensemble and pixel signatures | builder | Claude Opus 5.5 | not recorded | not recorded | commit trailer, 95535cd8 |
| v3 pixel signatures | reviewer | Opus 5.5, independent subagent | not recorded | not recorded | v3/PIXEL_SIGNATURES_REVIEW.md:3 † |
| CNN simulation, training and scoring jobs | builder | Claude Opus 5.5 | not recorded | not recorded | commit trailer, 841d2990 |
| CNN and Apple M2 Max Mac job reviews | reviewer | claude-opus-5-5, fresh-context subagents; some rounds recorded only as "Claude subagents" | not recorded | not recorded | mac/REVIEWS.md:3, 27, 37, 130, 194 †; mac/CNN_TRAIN_REVIEW_1.md:3 † |
| CNN cross-check | reviewer | gpt-6.1-sol | high | Codex CLI | review_cnn_crosscheck_codex/codex_run2.log:16, 20 ‡ |
| B1 residual mining | builder | Claude Opus 5.5 | not recorded | not recorded | commit trailer, b36f54a7 |
| B1 residual mining | reviewer | not recorded | not recorded | not recorded | frontier/B1/REVIEW_B1.md:3 † |
| B2 population inference | builder | Claude Opus 5.5 | not recorded | not recorded | commit trailer, 2d43315a |
| B2 population inference | reviewer | Opus 5.5, independent subagent | not recorded | not recorded | frontier/B2/REVIEW_B2.md:3 † |
| Fallback #4 refit (58y56_21) | reviewer | not recorded | not recorded | not recorded | v2/addenda/58y56_21/REVIEW.md:3 † |
| Supplementary scoring round | reviewer | Opus 5.5, independent subagent | not recorded | not recorded | v2/addenda/r2_supplement/REVIEW_CLAUDE.md:206 † |
| Supplementary scoring round | reviewer | gpt-6.2-astra | xhigh | Codex CLI | review_r2_supplement_codex/codex_run.log:12, 16 ‡ |
| Blind grading, 3-and-3 batches | graders | 3 claude-opus-5-5 and 3 claude-sonnet-5-5 | not recorded | not recorded | review_records/blind3g/NOTES.md:9 †; review_records/blind4_mixed/NOTES.md:5 † |
| Blind grading, richer cards | graders | six graders recorded as "Opus" | not recorded | not recorded | review_records/blind4_mixed/RICH2_RESULTS.md:4 † |
| Pack review, rounds 1 (rejected) and 2 | reviewer | gpt-6.3-astra | xhigh | Codex CLI | review_monday_pack_astra63/codex_r1.log:16, 20 and codex_r2.log:16, 20 ‡ |
| Pack fix check | reviewer | gpt-6.1-sol | high | Codex CLI | review_monday_pack_astra63/codex_fixcheck.log:16, 20 ‡ |
| Report reviews (v1 and v2) | reviewer | gpt-6.1-sol | high | Codex CLI | review_monday_pack_astra63/codex_report.log:16, 20 and codex_report_v2.log:16, 20 ‡ |
| Report writing (this document) | builder | Claude Opus 5.5 | not recorded | not recorded | commit trailers, 6df8ca3e and later |

**Blind graders.** The two 3-and-3 batches used six fresh agents each: three claude-opus-5-5 and three claude-sonnet-5-5. None was told what the set contained or saw the key. Because the Sonnet graders added no recall (Opus found 3, 3 and 4 of 7 planted lenses; Sonnet 2, 2 and 2), later weight-bearing batches used Opus graders only.

**How independence was kept.** No record shows a reviewer reviewing its own build: reviewers were started fresh. The review headers that record it say the reviewer had no part in the build. Where the OpenAI Codex allowance allowed, reviews went to a different provider (OpenAI) from the builder (Anthropic): the supplementary scoring round, the CNN cross-check, the pack and this report. When the Codex allowance was used up, fresh Claude Opus subagents reviewed instead; the review records say so. Those reviews are independent of the builder but not of its model family. Every result in this document was reviewed; for several stages the reviewer was another Claude model, not an OpenAI one.

<h2 class="nonum">Appendix H. Early exploratory work</h2>

Before the defined search began, the field was explored interactively with an OpenAI model (7 to 10 December). That work is not part of the search and gives no evidence about the 20 targets. Five figures are reproduced as indicative examples of that work. Each was traced to public Roman programme 1061 products; its caption names the product level: L2 (calibrated single exposures) or L3 (coadds). Figures from that work that used another programme, display images or data that could not be traced are left out.

<figure class="early"><img src="img/early_01_target.png" alt=""><figcaption><strong>Figure H1.</strong> Indicative early exploratory work, not one of the 20 (7 to 10 December). Product levels: L3 for the images (programme 1061 visit coadds of skycell 054m53x64y37); L2 for the ridge path (two calibrated F146 exposures, r0106101001001007001_0006 and _0007, detector WFI06). EUCL-DR1-L012487, a grade C ECLIPSE candidate, in registered, PSF-matched Roman images of programme 1061: (a) F062, (b) F158, (c) F158 with marks. The Euclid catalogue supplied only the galaxy position (white cross). The cyan ridge was measured in the Roman F146 data: its path was fixed in one F146 integration and then recovered in a separate integration. The 0.30″ circle marks the ridge, whose midpoint lies 1.381″ south-west of the catalogue centre. The dashed amber line is the axis of a proposed spectroscopic slit through the galaxy and the ridge; that spectrum was never observed. North is up and east is left in this figure.</figcaption></figure>

<figure class="early"><img src="img/early_05_two_candidates.png" alt=""><figcaption><strong>Figure H2.</strong> Indicative early exploratory work (7 to 9 December), not one of the 20. Product levels: L2 for the two F146 columns (calibrated exposures r0106101001001007001_0006 and _0007 on detector WFI06 for L012487; _0007 and _0008 on detector WFI04 for L011565); L3 for F106 and F213 (programme 1061 visit coadds of skycells 054m53x64y37 and 054m53x62y41). Two ECLIPSE candidates, EUCL-DR1-L012487 (top) and EUCL-DR1-L011565 (bottom), in independent Roman observations. The gold path was fixed in exposure A before exposure B and the other filters were examined; the same structure recurs in each. This is the independent-exposure test proposed in Section 10. Purple marks unusable pixels, bars are 1″ and each cutout has its own display stretch. North is up and east is left.</figcaption></figure>

<figure class="early"><img src="img/early_02_five_band.png" alt=""><figcaption><strong>Figure H3.</strong> Indicative early exploratory work, not one of the 20. Product level: L3 (programme 1061 visit coadds of skycell 054m53x63y39 in F062, F106, F146, F158 and F213; calibration 1.0.2). DES J0330−5228, one of six lens systems confirmed by Nord et al. (2016) [14]. Top: 2.6″ cutouts in each filter, each with its own display stretch. Two fixed 0.22″ apertures 0.65″ apart mark the published arc coordinate (red) and a ridge position chosen from Euclid (teal). Bottom: the local excess in each aperture after matching every filter to a common resolution; bars show one robust local sky scatter. The ridge repeats in all five filters, consistent with real sky structure rather than a single-filter artefact. What it is physically was left open. North is up and east is left.</figcaption></figure>

<figure class="early"><img src="img/early_03_two_colours.png" alt=""><figcaption><strong>Figure H4.</strong> Indicative early exploratory work, not one of the 20. Product level: L3 (programme 1061 visit coadds of skycell 054m53x64y37 in F062, F106, F158 and F213). EUCL-DR1-L012487, the galaxy of Figure H1, in two independent filter pairs. Left and centre: colour-difference maps. Each band's sky was subtracted and its stellar blur matched; the longer-wavelength image, scaled to the local host colour, was then subtracted from the shorter-wavelength one. Teal marks a deficit of shorter-wavelength light. The cross is the galaxy centre and the dashed curve is the ridge path fixed earlier. Right: ridge colour minus host colour for four strip settings; the ranges span nine host sectors at the same radius and are not statistical errors. North is up and east is left.</figcaption></figure>

<figure class="early"><img src="img/early_04_colour.png" alt=""><figcaption><strong>Figure H5.</strong> Indicative early exploratory work, not one of the 20. Product level: L3 (the same programme 1061 coadds and matched data as Figure H4). EUCL-DR1-L012487. (a) Continuum excess within 0.30″ of the ridge in four filters: circles are the measurement, bars span the azimuthal control sectors and squares use a radial host model. (b) The ridge colour of Figure H4 at two flank offsets, for the heritage (H) and partial (P) ridge paths. The ridge is redder than the host in both filter pairs. This is a measured colour only: no redshift or lensing claim follows from it.</figcaption></figure>

<div class="wide">
<h2 class="nonum pagebreak">Appendix I. Unmarked stamps</h2>

:::stamps-emp

:::stamps-fb

</div>

<h2 class="nonum">Appendix J. Reproducibility, provenance and review</h2>

- **Where to reproduce from.** Code, results, predeclarations and method are public at [{{REPO_URL}}]({{REPO_URL}}). METHOD.md there describes every stage in full.
- **Tables.** Generated by `pack/build_tables.py` from inputs listed with full SHA-256 hashes in `pack/INPUTS.json`. The build stops on any hash mismatch, repeated ID, broken ranking or count that differs from the reviewed values.
- **This document.** Built by `pack/report/build_report.py` from `pack/report/report.md`. The stamps come from `pack/report/make_stamps.py` and the marks from `pack/report/make_annotated.py`; both read only stored cutouts and records and log each file's SHA-256.
- **Pixel data.** The public MAST L3 coadds [1, 3] listed in `inventory/1061-skycell-products.json`.
- **Replay check.** In the public copy, on the Windows laptop, the stored-cutout route rescored empirical #1 (054m53x63y58_66) from its stored cutout and cached PSF and reproduced its single-start statistic (7859.885088350438) and θE (0.2801116628415789) exactly. That is one host at stage 1; it is not a replay of the whole search. Tables are reproducible from the published inputs; reproducing the search end to end also needs the 229.9 GB of coadds and, for some scripts, job components that are withheld (see the README).
- **Environment.** Python 3.12 with numpy, scipy, astropy, asdf and roman_datamodels; the CNNs used torch 2.15.0 on an Apple M2 Max.
- **Review trail (summary).** Each stage was predeclared, then given internal adversarial review by a separate AI model; none of this is independent scientific validation. The tables in this document passed two review rounds and a final fix check by OpenAI models (gpt-6.3-astra and gpt-6.1-sol). All analysis was done by Anthropic Claude agents working for Orb. The full review records, the job-runner records and the CNN training code are kept by Orb and are available on request.
- **Internal provenance.** In Orb's own repository the results are fixed at commit 90df1e8bbf277af7d1241fc3556209db1fe22823 and this report's first version at 24cf5ae24c3e7718445dcd8c29e7d142fc28940b. That repository is not public.

<h2 class="nonum">Appendix K. Ideas for future work (speculative, not run)</h2>

- **A next-generation ensemble (v4).** Its members and tests were predeclared (a CNN score, S2, S4 and the v2.2 median). No v4 results exist in the repository.
- **Real against simulated.** Test whether a CNN's contaminant class tracks realness rather than lens-ness. Score real non-lens hosts and real lenses against simulated lenses placed on real hosts, with training hosts held apart. Not run.
- **Telescopes cross-examining each other.** Predict what an object should look like in Euclid, Roman, Rubin and JWST. Treat disagreements as a discovery signal. Not run.
- **Arc texture and dark-matter substructure at survey scale.** Not run.
- **Symbolic regression of mass profiles** across many lenses. Speculative; not run.
- **The method itself.** Predeclared tests, adversarial AI review, measured negatives and full version logging, as an auditable protocol for AI-assisted searches. Practised here; not evaluated as a protocol.
