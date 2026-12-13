# Port notes: earlier Roman techniques brought into the full-field lens search

Written 11 Dec 2026 by the port agent (instructed by Ops through the lead). Code lives in `v3/ports/` (tests:
`v3/ports/test_ports.py`, run `python test_ports.py`), the PSF rerun in `review_records/phys_emp/`, and the v1.2
detector in `v1_2/`. Earlier-lane sources are under
`<ARCHIVE>\02_projects\orb-ai-rnd\roman-telescope\record-20261209\research\` (abbreviated `research\`).
Numbers marked UNVERIFIED were not checked against a file here.

## Standing rules adopted from this port

- **R1. Empirical PSF before any model fit or subtraction.** Gaussians stay only as smoothing kernels (S/N maps), never as models.
- **R2. Full 2D cross-convolution before any colour.** `ports/crossconv.py`.
- **R3. The rival-model gate is MANDATORY for every lens claim** (lead instruction, 11 Dec). Blends caused 13 of 15 persistent
  false alarms in their fusion study (inventory #5, UNVERIFIED against the RESULTS file). A candidate is called lens-like only
  if the lens beats BOTH the compact blend and the ring. Because their own evidence did not support automatic rejection
  (5.41-point loss bound at broad blur), a failed gate DEMOTES and annotates; it does not delete the candidate from the queue.
- **R4. Repeat exposures prove that light is real, not that it is a lens.** They are never a lens gate. Their numbers: 47/50
  lenses, 50/51 stretched galaxies and 35/43 rings reappeared; the repeat test removed 121/124 transients but lost 65/124
  real lenses (inventory #29, lesson 3). Use repeats only as a transient/artefact filter. L3 coadds share photons, so a
  "repeat" needs separate-visit coadds or the Level 2 parents.
- **R5. A redder arc must pass the dust check before its colour is counted as evidence.** `ports/dust.py`.
- **R6. Parity is reported only behind its power gate.** Otherwise the result is UNRESOLVABLE. `ports/parity.py`.

## 1. Empirical PSF

- **Source.** `research\roman-counterimage-20261208\REPORT.md` ("The detector change"), `PSF_SHAPE.md`, `empirical-psf.json`,
  `f158-parity\REPORT.md`.
- **What they found.** In F158, a Gaussian fitted to star CORES put 97.6-97.9% of the 0.60" light inside 0.20"; held-out stars
  gave 72.4-72.5% (F062: 98.4% against 83.6%). The oriented empirical PSF beat a circular average and the Gaussian on all six
  held-out stars. The choice flipped the sign of L011565's inner residual.
- **Verified on our cells** (`review_records/phys_emp/psf_check.py` -> `S/phys_emp/psf_check.json`). The four phys cells
  (63y64, 61y65, 62y63, 61y59) were used, with stars split even/odd into fit and held-out halves (10-12 held out, 9 used per
  fit PSF), PSFs built with `v2core.build_psf`, and EE(r)/EE(0.60") measured:

  | band | held-out stars EE(0.20") | empirical PSF | Gaussian (moment FWHM, as phys) |
  |---|---:|---:|---:|
  | F062 | 0.828-0.836 | 0.828-0.834 | 0.903-0.909 |
  | F158 | 0.735-0.738 | 0.734-0.740 | 0.811-0.814 |
  | F213 | 0.610-0.615 | 0.609-0.615 | 0.687-0.690 |
  | stack | 0.771-0.773 | 0.771-0.773 | 0.842-0.843 |

  Our held-out stars reproduce their measured fraction: F158 73.6% here against their 72.4%, and F062 83.3% against 83.6%.
  Our Gaussian error is smaller than theirs: 7-8 points, not 25. The phys Gaussian is sized from second moments inside
  7 px, so it is broader than a core-fitted Gaussian. It is wrong in both directions: it puts too LITTLE light in the core
  (EE(0.10") 0.28-0.38 against 0.37-0.49 measured) and too much inside 0.35" (0.991-0.999 against 0.93). The empirical PSF
  matches the held-out stars to 0.01 RMS in profile. `v2`'s cached PSFs (`S/v2work/ctx_*.npz`) are byte-identical to a fresh
  `build_psf` (max difference 0).
- **Ported.** `review_records/phys_emp/` is a copy of `phys/` with lens and source models convolved by the empirical stack
  PSF (`lensmodel._blur`). Colours use cross-convolution (technique 2), not Gaussian homogenisation. Two variants were run:
  empG (empirical models and colours, phys's Gaussian smoothing kernel) was run in full on the control and the three
  possibles. Instead of a full empE run, `curv_only.py` reruns test (c), the only test that uses the smoothing kernel, with
  each kernel on the same seed. Results are copied to `review_records/phys_emp/results/`.
  - **Overall verdicts are unchanged on all 4 objects and both criteria versions.** The control L003345 stays at "not
    supported" (v1) and "unresolved" (v2).
  - **Control counter-image failure is not PSF-caused.** With the empirical model, the predicted counter-image location
    shows a deficit (obs S/N -18.9 against -10.4 with the Gaussian), and injection recovery stays at about 0 (-0.09 against
    0.05). The host model absorbs the counter-image either way.
  - **Control curvature failure is not PSF-caused in substance.** The ridge centre stays 1.34-1.45" from the host with
    either kernel. The empirical kernel triples the Monte Carlo sigma (0.34" to 1.02"), so v1's verdict moves from FAIL to
    UNINFORMATIVE. That is a loss of power, not support for a lens.
  - **Does v1's Gaussian "matched filter" matter?** It only changes the category of a curvature verdict, never the
    overall verdict: 1 of 8 (object, version) curvature verdicts moved (control v1, FAIL to UNINFORMATIVE). The
    empirical kernel generally widens sigma (61y59 v2 2.9" to 7.3"). Curvature sigma also depends on the Monte Carlo RNG stream: 61y65 v2 is FAIL in the full run and
    UNINFORMATIVE in curv_only with the same kernel. Treat (c) verdicts near the 0.5 x radius limit as unstable.
  - empG changed two sub-verdicts on 62y63_192: v1 (a) PASS to FAIL (pieces disagree in colour after cross-convolution),
    and v2 (b) INCONCLUSIVE to PASS. Its overall verdict stays "not supported" because (c) fails.
- **Left out.** Their ORIENTED, sky-rotated PSF per target. Our cells are north-up L3 coadds, and `build_psf` stacks stars on
  the same grid, so orientation is already preserved. Spatial PSF variation inside a skycell is not modelled (one PSF per cell
  and band), which is UNVERIFIED as adequate.

## 2. Full 2D PSF cross-convolution before colour

- **Source.** `research\roman-counterimage-20261208\control\colour\colour.py` (`match`, `positive`, `metrics`), `REPORT.md`.
- **What they found.** Blurring each band with the other band's empirical 2D kernel matched held-out star stacks to 0.0013 and
  0.0010 in EE(0.20"). L012487's ridge came out 0.19-0.21 mag redder in F062-F158 and 0.09-0.10 mag redder in F106-F213, and
  stayed redder through all 32 variants.
- **Ported.** `ports/crossconv.py`: `cross_convolve(a, b, psf_a, psf_b, valid_a, valid_b)` with their coverage rule
  (cover >= 0.995), plus `matched_kernel`, `ee_fractions` and `match_check`. `v3core` can import it in place of `_xconv`;
  that is the v3 builder's switch, so v3core.py was not edited. `phys_emp` uses it for both colour pairs. Tests: a point source
  keeps its colour exactly at every radius. Gaussian homogenisation of winged PSFs leaves a >1% colour error that
  cross-convolution removes. On the real PSFs, the matched kernels agree exactly even though the raw PSFs differ by >0.05 in
  EE(0.20").
- **Left out.** Registration: our bands share one skycell grid (`cell.same_grid`), so no resampling is needed. Their per-star
  registration p90 gate applies to separate-visit mosaics, not to us.

## 3. Rival-model gate (lens vs compact blend vs ring)

- **Source.** `research\roman-band-test\PROTOCOL.md`, `RESULTS.md`, `models.py`.
- **What they found.** 240 simulated lenses and 1,200 controls, with a Gaussian sigma of 1.15 px. 3/6 false calls were removed
  (2 compact impostors, 1 ring) and 2/71 lenses were lost (called rings). At sigma 1.55 px, 7 were lost and the one-sided upper
  loss bound was 5.41 points, above their 5-point ceiling. On real display cutouts the verdict for L003345 flipped with the
  assumed blur. Their verdict was to use the gate to annotate, not to auto-reject.
- **Ported.** `ports/rival.py`. The compact blend is v2's own `alt` model (host + 2 free blobs), fitted with empirical PSFs;
  v2's score is already dBIC(blend - lens). The ring is NEW: a `v2core.Model` subclass (kind "ring", registered additively in
  v2core's lookup tables; v2's file is untouched). It fits host + full/lopsided elliptical ring centred on the host + one
  nuisance blob. It uses the same pixels, weights, PSFs and staging as v2. dBIC(ring - lens) carries v2's chi2nu correction
  and dk = 6. `gate()` returns LENS_PREFERRED only if both dBICs are > 0. Tests on v2's synthetic cell: an injected lopsided
  ring with no lensing gave blend dBIC +48,277 (v2 alone would call it a lens) and ring dBIC -10,724, so RING_PREFERRED, with
  r0 recovered at 1.000". Two real synthetic lenses (theta_E 1.5" and 1.0") stayed LENS_PREFERRED (ring dBIC +41,038 and
  +63,125).
- **Left out.** Their "one permitted suppressed counterimage" lens template: v2's SIE+shear lens already covers it. Their
  Gaussian-PSF template grid was replaced by v2's continuous fits with the empirical PSF. The fresh-population loss bound for
  THIS implementation is not measured (UNVERIFIED), which is why R3 demotes rather than deletes.

## 4a. Image parity (handedness)

- **Source.** `research\roman-counterimage-20261208\parity\REPORT.md`, `parity.py`, `f158-parity\REPORT.md`, `run.py`.
- **What they found.** L011565 recovered correct-handedness injections 9/47 in F146 and 34/80 in F158, both below their
  80% criterion. The direct and mirror forecasts correlated at 0.9944, and foreground mismatch exceeded the parity signal.
  Parity was not established at Roman resolution.
- **Ported.** `ports/parity.py`: a forecast from arc pixels only (back-projected source, forward-traced), a mirror (reflection
  of the intrinsic forecast about its principal axis, with flux and centroid conserved), a moment-matched smooth blob, their
  7-column nuisance-projected score, and the injection-power calibration on disjoint off-source blocks. **The result is
  UNRESOLVABLE unless corr(direct, mirror) < 0.98 and recovery >= 80%.** Tests: a compact source gives UNRESOLVABLE; a large,
  bright, asymmetric source gives DIRECT_FAVOURED or MIRROR_FAVOURED correctly. An SIS forecast reproduces the true
  counter-image (corr > 0.9, flux within 25%).
- **Applies?** Only as a gated diagnostic. Our possibles have FWHM 0.22-0.32" and small arcs, so their evidence predicts
  UNRESOLVABLE almost always. Their foreground-family stress test (most adverse host model) is not ported. It needs several
  host-model families per target, and v2 fits one.

## 4b. Dust-reddening check for redder arcs

- **Source.** `research\roman-counterimage-20261208\examiner\dust_audit.py`, `REPORT.md` (L012487 colour section).
- **What they found.** One CCM89 screen (R_V 3.1, z 0.64, f_nu ~ lambda^2) fitted to F062-F158 needed A_V 0.19. It forecast
  0.107 mag in F106-F213, inside the measured range. Dust alone explained the redness.
- **Ported.** `ports/dust.py`: `dust_check(excess1, pair1, z, pair2, excess2, err2|interval2)` returns DUST_COMPATIBLE,
  DUST_INCONSISTENT, NOT_REDDER or NO_SECOND_PAIR. The SVO filter XMLs are not on this host and there is no network, so
  TOP-HAT passbands are the default (UNVERIFIED). F062/F106/F158/F213 edges are quoted from their band-test RESULTS.md;
  F087/F129/F146/F184 come from general knowledge. Test: the top-hat version gives A_V 0.185 and forecast 0.104 against
  their 0.19 and 0.107.
- **Left out.** Real throughput curves; supply them via `bands=` when available. A host-z prior: the caller passes z.

## 5. Sector-withheld host subtraction (lead extra scope 2)

- **Source.** `research\roman-published-methods\METHODS.md`, `transfer_check.py`; inventory #24, lesson 2.
- **What they found.** On HST, a radial spline + quadrupole fitted with the measured 45-degree sector withheld (12-degree
  guard) kept 97.2-97.7% of injected arc light, against 74.2-80.4% unmasked. Untouched-host residual RMS rose from 1.119 to
  1.135. Real recovery did not rise (1/41 SLACS).
- **Ported.** `ports/sector_host.py`: v1's ring machinery, with each of 8 sectors predicted from the ring pixels outside it
  ± 12 degrees, even harmonics m <= 2, and v1's clipping and smoothing. Synthetic test (q = 0.7 de Vaucouleurs host, arc at
  1"): retention 0.908 sector against 0.560 for v1's m <= 8 per-ring model. Known cost: untouched-host residual RMS at
  1-3.5" is 3.1x v1's with m <= 2 and equal to v1's with m <= 4. v1.2 (`v1_2/cell12.py`) is v1 with this host model; the
  measurement on real cells is in section 8.

## 6. Foreground-aware (core-crossing) ranking (lead extra scope 3)

- **Source.** `research\roman-overnight-20261208\hff_multifield\score.py`, `grader\REPORT.md`, `DETECTOR_DECISIONS.md`;
  inventory #9, lesson 4.
- **What they found.** 4 Frontier Fields at 20 reviews each: 7 -> 21 of 159 known images, core crossings 46 -> 6, all four
  fields improved (sign test p = .0625). At large budgets a few images were displaced, so the full queue is kept.
- **Ported.** `ports/core_cross.py`: `core_list` (their bright, extended-core rule with verbatim pixel parameters),
  `crosses_core` (polyline within 0.30"), `rerank` (a stable demotion: nothing removed, `original_rank` recorded) and
  `path_from_pixels` (segments to polylines). Tests: the extended core is found and a compact star is not; a crossing path is
  demoted to last; the candidate's own host core can be excluded.
- **Left out / open.** Their HST pixel scale was not re-checked, so the pixel parameters are used unchanged on 0.055"
  pixels (UNVERIFIED angular equivalence). In our per-host search the main use is neighbour cores inside the 4" cutout. Not
  yet wired into a ranking run.

## 7. Technique inventory (63 techniques, 15 lessons): disposition

Inventory: `<ARCHIVE>\02_projects\astro-imaging\roman-fullfield-lens-search-20261211\TECHNIQUE_INVENTORY_FROM_CODEX_2026-12-07_10.md`.

| # | Technique | Disposition | Reason |
|---|---|---|---|
| 4 | lens / blend / ring comparison | ADOPTED, mandatory (R3) | `ports/rival.py` |
| 9 | foreground-aware ranking | ADOPTED | `ports/core_cross.py`; best recorded ranking gain |
| 24 | sector-masked foreground | ADOPTED | `ports/sector_host.py`; v1.2 decision in section 8 |
| 25 | empirical 2D PSF | ADOPTED (R1) | verified on our cells; `phys_emp` |
| 26 | cross-band PSF matching | ADOPTED (R2) | `ports/crossconv.py` |
| 29 | freeze A / score B (repeats) | ADOPTED ONLY AS TRANSIENT FILTER (R4) | proves light is real, not lensing |
| 33 | dust-screen check | ADOPTED (R5) | `ports/dust.py` |
| 38 | parity test | ADOPTED, gated (R6) | `ports/parity.py`; expected UNRESOLVABLE at our resolution |
| 5 | blends dominate false alarms | ADOPTED as evidence for R3 | count UNVERIFIED against its RESULTS file |
| 19 | single-band calibrated pixels | ALREADY IN USE | v1/v2 score L3 bands, never display images |
| 28 | saturation / mask audit | ALREADY PARTLY IN USE | v1/v2 refuse edge/gap cutouts; saturation flag not ported (DEFERRED) |
| 30 | ridge-minus-flank with rotations (positive contrast required) | DEFERRED | candidate-grading stage, not the search; lesson 8 noted |
| 31 | registration gate | NOT NEEDED | bands share one skycell grid |
| 32, 34 | colour of excess, 5-band photometry | DEFERRED to the dossier stage | crossconv makes them possible |
| 35 | band choice (F062 for star-forming arcs; never require all bands) | ADOPTED AS ADVICE | v1 requires >= 2 bands, not all; no code change |
| 8 | recentring on measured light | DEFERRED (partly present) | v1 centres on the catalogue centroid (no recentring); v2 frees the host centre only by +-1 px (D6); their shifts were median 0.77" on HST snapshots, so a recentring slice is open |
| 12, 13 | compact-pair search, best-pair retention | DEFERRED | separate detector; worth a scoped slice |
| 16 | infrared-selected host census | DEFERRED | host roster change; out of this port's scope |
| 17 | tiling, caching, dedupe | ALREADY IN USE | run_field / v2work caches |
| 53, 54, 55 | physical injections of real profiles, impostor classes, real benchmarks | DEFERRED, flagged | our injections are analytic SIE/SIS (lesson 5: analytic arcs flatter detectors) |
| 56, 57, 58, 59 | forward-model checks, preregistration, fixed budget, qualification arithmetic | ALREADY IN USE (56, 57) / DEFERRED (58, 59) | |
| 11, 18 | giant-arc multiscale, cluster blind search | REJECTED for now | galaxy-scale search; cluster fields need their own chance-coincidence control |
| 1, 20, 21, 22, 23 | display composite, sharpening, unmasked smoothing as scoring image, compact subtraction, multi-view consensus | REJECTED | failed in their tests |
| 2, 3, 6, 7, 10, 14, 15, 36, 37 | earlier detectors, curve tracing, curvature gating, disagreement ranking, colour+knot reranker, bent profile, texture forecast | REJECTED | failed or no gain in their tests (10: record shape, never gate on it) |
| 27 | foreground-family sensitivity | DEFERRED | requires multiple host families; withhold grades when they disagree (lesson 9) |
| 39, 40, 41, 42, 50, 51 | catalogue/optical/Euclid cross-checks, forced photometry, slit and archive checks | DEFERRED to the dossier stage | candidate grading, not the search |
| 43-49, 52 | spectroscopy and grism planning | OUT OF SCOPE | follow-up planning (45, 47 failed) |
| 60-63 | weak lensing, masses, stellar bands, Apple M2 Max Mac plumbing | OUT OF SCOPE | separate science / infrastructure |

Lessons 1-4 are encoded as R1, R5/section 5, R4 and R3 plus section 6. Lesson 8 (positive contrast, not rank) is recorded
for the grading stage. Lessons 5 and 12 mean that every recall number here is on analytic injections and is optimistic.

## 8. v1 vs v1.2 measurement and decision (lead, Ops rule set in advance)

Code: `v1_2/cell12.py` (v1 process_host with the sector host model; `cell.py` untouched), `v1_2/compare.py` (paired v1/v1.2
on the same nulls and injections, via calibrate.py's injection machinery), `v1_2/decide.py`. Outputs: `S/v1_2/val*`, `train*`,
`final_decision.json`. Validation: 4 cells (61y59, 61y61, 62y57, 63y58), 1,600 nulls, 672 paired injections (theta_E 0.8-2.5",
mag 21-23). Training retention: 63y64 + 60y62, 120 injections.

| | v1 | v1.2 |
|---|---:|---:|
| arc-light retention, median (validation) | 0.729 | 0.947 |
| retention, median (training) | 0.748 | 0.964 |
| fraction of injections keeping < 90% | 0.81 | 0.41 |
| T at matched null | 200 (frozen) | 186 |
| validation null (n=1600) / UL95 | 0.0150 / 0.0210 | 0.01875 / 0.0253 |
| recall, pooled | 185/672 = 0.275 [0.242, 0.311] | 139/672 = 0.207 [0.177, 0.240] |

Retention is better in every cell (v1 0.70-0.75, v1.2 0.93-0.95). **Rule outcome: v1.2**, because v1 keeps < 90%.
**But v1 recalls more injections at matched false alarms, beyond the 95% intervals.** The m <= 2 sector model leaves more
host structure (section 5 cost), which raises the null rate and forces a lower T, and the extra arc light does not make up for
that. Flagged to the lead for Ops: the rule as written picks the detector with lower recall. An m <= 4 sector model (equal host
residual on the synthetic test) is the obvious next variant; it was not run here.

Recorded downstream (lead, commit cf48e264, versions.jsonl): the Ops override keeps v1.1 (T=200) as the flagging scorer and
uses v1.2 as an ensemble feature. The measurement line (version "v1.2") is appended after it.
