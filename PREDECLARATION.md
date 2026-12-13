# Predeclaration: Roman Abell 3128 full-field galaxy-scale lens search

Written 11 Dec 2026 before any un-injected host has been scored. Instructed by Ops. Part A is frozen now. Part B (the numeric threshold T) is filled in by the rule below from calibration.json only, then this file is hashed and the hash recorded in the git history before search.py runs on any un-injected host.

## Part A: frozen now

**Data.** Public programme-1061 L3 skycell coadds, calibration software 1.2.0, 118 skycells × F062/F106/F146/F158/F213 (MAST, inventory/1061-summary.json). Detection uses the inverse-variance stack of F106+F146+F158 on the common skycell grid (0.055″ pixels). Each band is measured separately for colour and multi-band consistency. The F146 L3 catalogue provides the hosts.

**Hosts.** `is_extended` true and F146 kron AB magnitude 15.0–22.0. Hosts within 4″ of a cell edge or with <90% valid pixels in an 8.8″ cutout are recorded as not searchable. Overlapping skycells: a host is processed in every cell that holds it, and duplicates are merged by sky position (0.3″) keeping the cell with the largest valid fraction. The search area is the union of searchable host cutouts, reported in arcmin².

**Method.**
1. Host model: per-ring (1 px) robust fit of azimuthal harmonics m=0,2,4,6,8, with one-sided clipping (+2.5σ/−4σ), smoothed over 3 rings, out to 4″.
2. Residual smoothed with a Gaussian of the measured stack PSF; S/N normalised by the empirical robust scatter outside 0.3″.
3. Segments above smoothed S/N 2.0 are characterised.

**Geometry criteria (criteria.py, GEOM).** All of the following:
- arc radius 0.40–3.00″;
- azimuthal extent ≥25° and tangential length ≥0.40″;
- length/width ≥2.0;
- principal axis within 25° of tangential;
- if the extent is ≥60°, curvature about the host must fit no worse than a straight segment;
- S/N ≥3 in at least 2 individual bands.

**Threshold rule for T.** T is the smallest value on the grid {4,5,6,7,8,10,12,15,20} at which the flag rate on random-sky null positions is ≤2.0%, pooled over the calibration cells. If no grid value meets this, T=20 and the result is reported as uncalibrated.

**Completeness.** SIS lens, elliptical exponential source with r_e 0.10–0.30″ and β uniform within 0.5 θ_E, flat f_ν (same AB magnitude in every band). Injected on real hosts at θ_E ∈ {0.5,0.8,1.2,1.8,2.5}″ and total lensed AB ∈ {21,22,23,24,25}. Recovered = a passing arc whose midpoint lies on the injected light (dilated 0.2″). Noise-free injections, so source shot noise is neglected (stated limitation).

**Review budget.** Every host passing at T, up to 80. If more than 80 pass, the top 80 by stack S/N plus 20 drawn at random (seed 20261211) from the rest. One blind independent Claude reviewer grades them, mixed with ≥10 injected positives and ≥10 known non-lenses (ECLIPSE grade X, and random hosts that did not pass). The reviewer is not told the mix ratio or any detector scores.

**Rejection before review.**
- Cross-match within 5″ of the host against ECLIPSE (all grades), SIMBAD gravitational-lens object types and the published DES lens-candidate tables in VizieR. Known systems are removed from the "new" list and reported as recoveries.
- Artefact checks: diffraction spike (arc aligned with a bright star's spike pattern within 10″), cell or detector edge, saturation.

**What counts as a new candidate we stand behind.** All of: passes T and geometry; not in any known list; reviewer grade A ("definite or probable lens") or B ("possible lens, needs follow-up"); survives the artefact checks; and arc light present in ≥2 bands. Grade A or B with a counter-image or colour different from the host is reported as Tier 1. Grade B without either is Tier 2. Everything else is reported as a rejection, with its reason. A null result is a valid outcome. Nothing is called a confirmed lens without spectroscopy.

**Known scope limits.** Galaxy-scale lenses only (θ_E ≤3″). Group and cluster arcs (e.g. DES J0330−5228, arc about 5″ from its host) are out of scope. Einstein rings of near-uniform brightness are partly absorbed by the m=0 term, so ring completeness is reported separately and is expected to be low.

## Amendments (all made before any un-injected host was scored)

**A1 (11 Dec, 00:55 UK; injected sources only).** Cartesian length/width understated the elongation of curved injected arcs (a clean magnitude-21 arc measured about 2.0). It is replaced by polar elongation = tangential length / max(radial FWHM, 0.25″) ≥ 2.5. Bug fixes (no criterion change):
- NaN harmonic coefficients;
- crash on edge hosts;
- PSF star selection used nn_distance as if in pixels (it is in arcsec).

**Calibration attempt 1 result (cell 054m53x60y62, 400 null positions, 55 hosts × 25 injections).** The random-sky null flag rate was 14.5% at every T in {4…20}: real neighbouring galaxies give arc-like segments far above S/N 20. Under the frozen rule this is T=20, **uncalibrated**. The recovery test also counted chance overlaps with segments already present. This attempt is not used for the search.

**A2 (11 Dec, 01:15 UK, written before any attempt-2 feature is inspected).**
- *Recovery.* An injected arc counts only if the same host had no segment at that place with ≥0.5× the matched S/N before injection. The un-injected baseline is held in memory only, never written.
- *Features.* Each segment also records a circle-fit radius of curvature and centre offset, radial width, and per-band S/N and flux.
- *Cut-selection rule.* Choose the combination from the fixed menu below that maximises mean completeness over θ_E ∈ {0.8,1.2,1.8,2.5}″ and magnitude ∈ {21,22,23}, subject to a pooled random-sky null flag rate ≤2.0% over the calibration cells (054m53x60y62 and 054m53x63y64). Ties go to the simpler combination (fewer active cuts), then the higher T.

| Cut | Options |
|---|---|
| T | 20, 30, 50, 80, 120, 200 |
| min azimuthal extent | 25°, 40°, 60° |
| max radial FWHM | none, 0.60″, 0.45″, 0.35″ |
| curvature | none, or: if tangential length ≥0.6″, radius of curvature / radius in [0.5, 2.0] and centre offset / radius ≤0.6 |
| min bands at S/N ≥3 | 2, 3 |

- *If no combination meets 2%:* the one with the lowest null rate is used, reported as **uncalibrated**, with its measured null rate stated as the expected false-alarm rate per host.
- *Recording.* The chosen combination and the completeness grid go into Part B, committed before search.py runs.

## Part B: filled from the attempt-2 calibration by rule A2 (11 Dec, 01:30 UK)

Calibration cells 054m53x60y62 and 054m53x63y64: 1200 random-sky null positions and 80 hosts per cell × 25 injection settings. Feature files: calibration/feat_60y62.json and calibration/feat_63y64.json. Selection output: calibration/cuts.json.

**Selected cuts (calibrated).** These apply on top of A1 geometry (radius 0.40–3.00″, tangential length ≥0.40″, polar elongation ≥2.5, misalignment ≤25°, curvature no worse than straight when extent ≥60°):
- T = 200 (integrated stack S/N);
- minimum azimuthal extent 60°;
- maximum radial FWHM 0.6″;
- curvature cut off;
- S/N ≥3 in ≥2 bands.

**Pooled random-sky null flag rate: 1.58%** per position. This is the expected false-alarm rate per host before review.

**Completeness** (recovered fraction, n):

| θ_E \ AB mag | 21 | 22 | 23 | 24 | 25 |
|---|---:|---:|---:|---:|---:|
| 0.5″ | 10% (153) | 10% (153) | 4% (153) | 1% (153) | 0% (153) |
| 0.8″ | 32% (153) | 21% (153) | 12% (153) | 1% (153) | 0% (153) |
| 1.2″ | 41% (153) | 26% (153) | 21% (153) | 5% (153) | 0% (153) |
| 1.8″ | 41% (153) | 29% (153) | 15% (153) | 1% (153) | 0% (153) |
| 2.5″ | 20% (153) | 10% (153) | 3% (153) | 0% (153) | 0% (153) |

Objective (mean over θ_E 0.8–2.5″ × magnitude 21–23): 0.225.

**Consequences, stated before search.**
- Galaxy-scale arcs fainter than total AB about 23.5 are essentially undetectable with this method on these data.
- About 1.6% of hosts will flag without a lens, so a field of N hosts yields about 0.016 N detector flags. The predeclared review budget (top 80 by stack S/N plus 20 random) and the blind reviewer do the rest.
- Completeness at θ_E 0.5″ is ≤10% (PSF 0.25″).
