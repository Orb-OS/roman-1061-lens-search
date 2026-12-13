# Pixel-level arc signatures (exploratory research track)

Written 11 Dec 2026 by the pixel-signature research agent, instructed by Ops through the lead, from Josh's idea.
Code is in `v3/signatures/`: `sigs.py` holds the signatures, `stamps.py`, `stamps_npz.py` and `build_plan.py` hold the data, and `eval_sigs.py` runs the evaluation. Tests: `test_sigs.py`, 6/6 pass. Results are in `v3/signatures/results/`. Scratch outputs are under `S/sigwork/`, where S is the scratchpad.
Only numpy, scipy and astropy/asdf were used, as one process with BLAS threads set to 1. Nothing in v1, v2 or v3 was modified; v2 and v3 are imported.

**Status: exploratory.** Independently reviewed (`v3/PIXEL_SIGNATURES_REVIEW.md`, ACCEPT-WITH-CHANGES, review of d962b390); this version folds in that review. Every number is from one run on local cells.

**Read the post-review held-out numbers first.** The section [Post-review rescoring](#post-review-rescoring-disjoint-subset-host-cluster-cis) gives the numbers to use: held out, on the subset disjoint from development, with host-cluster CIs. They supersede the development numbers and the first held-out table for any decision.

| signature | development AUC | held-out AUC, disjoint subset (132 injections on 33 hosts vs 68 nulls; host-cluster 95% CI) | injected vs own host (unpaired) |
|---|---|---|---|
| S2 tangential ridge fraction | 0.73 | 0.711 [0.618, 0.797] | 0.668 [0.596, 0.748] |
| S4 H0 tangential persistence | 0.75 | 0.632 [0.529, 0.730] | 0.661 [0.595, 0.728] |
| S7 scattering classifier (frozen) | 0.77 | 0.729 [0.639, 0.812]; **out of every claim: FAILS the S7 retest** (`signatures/results/S7_RETEST.md`) | 0.661 [0.587, 0.742] |

- S2, S4 and S7 cannot be told apart held out: every pairwise difference crosses 0 under a host-cluster bootstrap.
- S2 + S4 alone reaches 0.699 on v2's injections (set A); adding v2's raw ΔBIC does not help (difference −0.000 [−0.046, +0.046]).
- The artefact checks pass for S2 and S4, but they do not test injection realism.

## Headline (development run)

1. **Three signatures carry signal that the v1 and v2 scores do not.** Each AUC is against 399 held-out non-lens hosts, and ρ is the Spearman correlation with v2's ΔBIC.

   | signature | AUC | ρ with v2 ΔBIC | other notes |
   |---|---|---|---|
   | S2 tangential ridge fraction | 0.73 | 0.25 | Passes the host-population controls cleanly. |
   | S4 tangentially elongated H0 persistence | 0.75 | 0.08 | Least correlated with v2. |
   | S7 scattering transform with an LDA | 0.77 | (not computed) | Learned, so needs a fresh held-out check. |

2. **A rank-sum of S2 and S4 gives AUC 0.78 [0.74, 0.81].** Adding v1 arc S/N takes it to 0.79 [0.76, 0.82].
   - For comparison, v1 arc S/N alone scores 0.67.
   - v2 ΔBIC alone scores 0.55 on the subset that has v2 scores. That is the raw ΔBIC; v2's thresholds and physical checks are not used here.
3. **Drop these:**
   - S3 cross-band coherence (AUC 0.44, below chance);
   - S4 H1 ring (0.49);
   - S6 composite and parity (≈0.5);
   - S1 shuffle-z (0.55);
   - S5 entropy (0.55).
4. **The real lenses rank well on several of the new signatures, but v1 misses two of them.**
   - L003345 (grade A) ranks in the top 0–3% of nulls on S5, S6 counter S/N and S7.
   - L013749 (grade A, NPZ only, UNVERIFIED calibration) ranks in the top 0.5–6% on S1, S2, S4, S5, S6, S7 and the LDA.
   - v1 arc S/N gives both L013749 and L012487 a score of 0, so 100% of nulls tie or beat them.

## Data (fixed before any score was seen)

**Residuals.**
- Source: detector v2's stage-1 host fit (`v2core.stage_host`), a double Sérsic on the detection stack with the empirical PSF and positive clipping. Per-band host amplitudes and backgrounds are re-solved at that shape, exactly as `v3core.ColourChannel` does it.
- Stamp: the 3.4" fit box, 125×125 px at 0.055"/px.
- Per-pixel σ = sqrt((s·err)² + (0.03·host)²), which is v2's noise model. v2's external-source mask is applied.
- I chose v2's fit over v1's harmonic isophote model because v1's m=0 ring term with clipping can absorb a ring.

**Positives: 320 injections, all in the training cells 60y62 and 63y64.**
- 200 are v2's own training injections, re-rendered exactly from their stored truth parameters with the partner-cell PSF. Their v2 ΔBIC is known.
  - θE on the grid 0.5 / 0.8 / 1.2 / 1.8 / 2.5".
  - Lensed source magnitude F146 21.5–25.
- 120 are new injections with θE drawn from a lognormal (median 0.85", σ_ln 0.45, clipped to 0.3–2.5"). They use the same v2 injection code (`inject_v2.draw_params` and `render`) on the same red matched-host selection.
- v2's held-out-cell injections were not used, to save fit time.

**Nulls: 399 hosts, all outside the training cells.** ECLIPSE positions are excluded within 8" (stricter than the 5" asked).
- v2's held-out null hosts in 61y59, 61y61, 62y57 and 63y58 (120, v2 ΔBIC known), plus 30 extra v1-population hosts per held-out cell.
- 15 v1-population hosts in each of 61y65, 62y63, 63y57, 56y63, 57y64, 57y66, 58y60, 59y66, 61y55, 59y61 and 59y63.
- 4 of these were lost at cell edges.
- The 120 training-cell nulls are used only to fit the S7 LDA and for the paired control.

**Real lenses.**
- L003345 (A, 63y64).
- L012487 (C, 63y64), scored at both the ECLIPSE position and the catalogue host.
- L013749 (A). Its pixels exist only as a 9.2" review NPZ, so the err is a constant from the sky and the PSF is a default Gaussian (**UNVERIFIED calibration**).
- L016185 (B, 59y66) fell off the cell edge of the 12" v2 stamp at both seeds and could not be scored.

**Other scores used for comparison.**
- v1 arc S/N was recomputed on the same (injected) pixels with `cell.process_host` exactly as `search.py` does it: the maximum `sn_int` over geometry-passing arcs.
- v2 ΔBIC is taken from `S/v2work/{train,heldout}_*.jsonl` where it exists.
- v3 scores were not available for these hosts (no v3 run output covers them). The v3 correlation is therefore **not measured**.

**Preprocessing common to all signatures.** Host-model residuals carry large smooth structure: median smoothed S/N of −2 to −9 on the test hosts. So each band is band-passed with a difference of Gaussians (σ_PSF minus 4σ_PSF, normalised convolution), divided by σ, and rescaled to unit robust scatter over the 0.25–3.2" annulus.

## Results

AUC is Mann–Whitney with a 95% CI from 1000 bootstrap resamples, injections against held-out nulls.
- ρ v1 and ρ v2 are Spearman correlations over positives plus nulls. For ρ v2, n = 320, being the hosts with a v2 score.
- "Paired" is P(score with injection > score of the same host without it), over 200 pairs.
- "Host-only" is the AUC of the uninjected matched hosts against the general nulls. 0.5 means the signature is not just separating host type.
- Times are per host on the loaded Windows laptop, single thread. The shared preparation step adds 0.03 s.

| signature / feature | AUC [95% CI] | θE 0.3–0.6 | 0.6–1.0 | 1.0–1.5 | 1.5–2.5 | ρ v1 | ρ v2 | paired | host-only | v2 rank + X | s/host | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 polar line peak (raw) | 0.701 [0.660, 0.736] | 0.70 | 0.75 | 0.72 | 0.65 | 0.35 | 0.02 | 0.64 | 0.51 | 0.64 | 0.10 | conditional (redundant with S4, ρ 0.80) |
| S1 peak, z vs block-shuffle | 0.551 [0.509, 0.594] | 0.56 | 0.51 | 0.57 | 0.57 | −0.01 | −0.04 | 0.60 | 0.45 | 0.56 | 0.10 | drop |
| **S2 tangential ridge fraction** | **0.729 [0.693, 0.766]** | 0.71 | 0.74 | 0.77 | 0.71 | 0.37 | 0.25 | **0.79** | 0.52 | 0.67 | <0.01 | **keep** |
| S2 tangential ridge S/N | 0.692 [0.655, 0.731] | 0.68 | 0.69 | 0.73 | 0.68 | 0.35 | 0.27 | 0.78 | 0.51 | 0.64 | <0.01 | keep (alternative form of S2) |
| S2 coherence length | 0.705 [0.666, 0.743] | 0.70 | 0.71 | 0.71 | 0.70 | 0.24 | 0.26 | 0.60 | 0.61 | 0.64 | <0.01 | drop (host-type leak 0.61) |
| S3 cross-band coherence | 0.444 [0.404, 0.486] | 0.46 | 0.41 | 0.46 | 0.45 | −0.07 | 0.09 | 0.53 | 0.57 | 0.49 | <0.01 | **drop** |
| **S4 H0 tangential persistence** | **0.746 [0.709, 0.781]** | 0.71 | 0.76 | 0.75 | 0.75 | 0.30 | **0.08** | 0.65 | 0.55 | **0.71** | 0.15 | **keep** |
| S4 H1 ring bottleneck | 0.494 [0.477, 0.510] | 0.48 | 0.50 | 0.49 | 0.50 | 0.06 | 0.05 | 0.50 | 0.49 | 0.54 | 0.15 | drop |
| S5 multi-segment source-plane collapse | 0.678 [0.636, 0.717] | 0.62 | 0.69 | 0.71 | 0.69 | 0.37 | 0.03 | 0.64 | 0.56 | 0.63 | 0.12 | conditional |
| S5 compression | 0.626 [0.584, 0.667] | 0.52 | 0.64 | 0.67 | 0.65 | 0.18 | 0.16 | 0.55 | 0.52 | 0.61 | 0.12 | drop |
| S5 entropy gain | 0.551 [0.508, 0.590] | 0.45 | 0.57 | 0.60 | 0.57 | 0.02 | 0.15 | 0.55 | 0.49 | 0.56 | 0.12 | drop |
| S6 counter-image S/N | 0.649 [0.609, 0.687] | 0.56 | 0.65 | 0.72 | 0.67 | 0.32 | 0.02 | 0.54 | 0.57 | 0.66 | 0.01 | conditional (environment, not injected counter-images) |
| S6 composite (colour, SB) | 0.454 [0.416, 0.493] | 0.40 | 0.44 | 0.55 | 0.44 | 0.16 | −0.05 | 0.45 | 0.47 | 0.55 | 0.01 | drop |
| S6 parity | 0.508 [0.467, 0.551] | 0.47 | 0.51 | 0.47 | 0.56 | −0.03 | −0.02 | 0.54 | 0.52 | 0.55 | 0.01 | drop |
| S7 scattering, tangential/radial ratio | 0.679 [0.641, 0.718] | 0.71 | 0.72 | 0.70 | 0.60 | 0.44 | 0.13 | 0.78 | 0.54 | 0.62 | 0.08 | keep (training-free form) |
| **S7 scattering, LDA** (see note) | **0.766 [0.725, 0.807]** | | | | | | | 0.88* | 0.57 | | 0.08 | **keep, pending a fresh held-out test** |
| *v1 arc S/N (baseline)* | 0.666 [0.632, 0.700] | 0.60 | 0.67 | 0.69 | 0.69 | 1 | 0.07 | 0.63 | 0.56 | 0.65 | 0.28 | |
| *v2 ΔBIC (baseline, 200 grid injections vs 120 nulls)* | 0.554 | | | | | 0.07 | 1 | 0.58 | 0.48 | | ~40 (full v2) | |

Notes on the table:
- "v2 rank + X" is the rank-sum of v2 ΔBIC and X, evaluated on the v2 subset (200 grid injections, 120 nulls). v2 alone scores 0.554 there.
- **S7 LDA.**
  - It is a ridge-Fisher LDA on 60 log scattering coefficients (12 first-order, 48 second-order).
  - It was fitted on the training-cell injections on even host labels (n=163) against the training-cell nulls (n=120).
  - It was tested on the odd-label injections (n=157) against the 399 held-out nulls.
  - \*Its paired value includes training hosts, so it is optimistic.
  - Its host-only value of 0.57 shows some host-type leakage.
- θE bins are the true injected θE.
- **Stamp cost.** The v2 stage-1 host fit costs 8.3 s/host on average, which is the dominant cost. v2 and v3 already pay it, so each signature adds only its own column.

**Ensembles (rank-sum), AUC against held-out nulls:**

| ensemble | AUC [95% CI] |
|---|---|
| S2 + S4 | 0.781 [0.743, 0.812] |
| S2 + S4 + S7 ratio | 0.779 [0.740, 0.809] |
| v1 + S2 + S4 | 0.791 [0.758, 0.821] |
| all six kept or conditional features | 0.775 [0.734, 0.805] |

Adding more weak, correlated features does not help.

**Correlations between signatures** (Spearman over positives and nulls):
- S1–S4: 0.80 (redundant);
- S5–S6: 0.74;
- S2–S7: 0.56;
- S2–S4: 0.44;
- S4–S7: 0.18.

**Real lenses.** Each value is the fraction of the 399 held-out nulls scoring at or above the lens, so lower is better.

| lens | S1 raw | S2 frac | S4 H0 | S5 multi | S6 snB | S7 ratio | S7 LDA | v1 arc S/N |
|---|---|---|---|---|---|---|---|---|
| L003345 (A) | 0.10 | 0.23 | 0.21 | **0.02** | **0.00** | **0.03** | **0.03** | 0.15 |
| L013749 (A, NPZ, UNVERIFIED calibration) | 0.05 | **0.03** | **0.04** | 0.06 | **0.03** | **0.04** | **0.005** | 1.00 (no arc) |
| L012487 (C), ECLIPSE position | **0.02** | 0.38 | 0.04 | 0.26 | 0.48 | 0.35 | 0.08 | 1.00 (no arc) |
| L012487 (C), catalogue host | **0.02** | 0.44 | 0.06 | 0.49 | 0.76 | 0.22 | **0.03** | 1.00 (no arc) |

Three lenses (four seeds) are far too few to rank signatures on. They are consistent with the injection results, and they show that v1 sees no geometry-passing arc in two of the three.

## Findings and caveats

- **The positives are hard by construction.** Lensed F146 runs from 21.5 to 25, so many injections are below any detector's reach, and every AUC is over all of them. The relevant comparison is against v1 (0.67) and v2 raw ΔBIC (0.55) on the same sets.
- **v2's raw ΔBIC is a weak ranker here.** It scores 0.554 against held-out nulls, and its null hosts include ΔBIC values in the thousands. This agrees with the v2 records and the failed offset test. v2's decisions use thresholds plus physical checks, which this study does not evaluate.
- **S3 fails for a physical reason.** Host-model error has the same shape in every band, so it is coherent across bands. Null hosts with structure (spiral arms, dust lanes, neighbours) are more band-coherent than faint injected arcs. A useful cross-band statistic must remove the host-shaped component first, which v3's colour-difference channel already does.
- **S4 H1 (the ring around the centre) never closes at these S/N levels.** Real lenses also score 0 on it (null fraction 1.00). Its useful topological content is in H0: persistent, tangentially elongated superlevel components.
- **S6 parity is uninformative**, as predicted by PORT_NOTES R6: arcs are about 1 PSF wide radially. The counter-image S/N tracks the environment (paired 0.54) more than the injected counter-images, although L003345 is the top-ranked host on it.
- **S5 cannot discriminate a single arc from a single blob.** A single arc and a single blob both collapse near θE, so S5 rewards multi-segment collapse. Any two blobs on opposite sides at similar radius also collapse, which is the doubles degeneracy. Its low correlation with v2 (0.03) is its main value.
- **Host-type leakage:**
  - S2 fraction (0.52), S1 raw (0.51) and S7 ratio (0.54) show essentially none.
  - S2 coherence length (0.61) and the S7 LDA (0.57) show some, and should be checked against host-matched nulls before use.
  - On the 40 held-out matched nulls, S4 scores 0.78 and S2 fraction 0.69.
- **Not done:**
  - the S7 learned-feature check on a fresh held-out injection set;
  - v3 correlation (no v3 scores for these hosts);
  - L016185 (edge);
  - per-magnitude bins;
  - a calibrated L013749 stamp (needs the cell's PSF and err, not the NPZ).

## Recommendations

1. **Keep S2 (tangential ridge fraction) and S4 (H0 tangential persistence) as ensemble candidates.**
   - S2 is essentially free and passes the paired and host controls.
   - S4 is the most independent of v2 (ρ 0.08) and lifts v2 the most in a rank-sum (0.554 to 0.709).
   - Next step: rerun both on v2's 200 held-out-cell injections, which have v2 scores, before any adoption.
2. **Keep S7 (scattering) as the one learned feature, but only after a fresh held-out test** and with a host-matched null set, because its host-only AUC is 0.57. The training-free tangential/radial ratio is an acceptable fallback (0.68).
3. **Conditional:** S5 multi-segment collapse and S6 counter-image S/N. They are low-correlation with v2 and rank L003345 at the top, but are weak on injections. Revisit them with brighter injections or as a gate inside v2's counter-image check.
4. **Drop:** S3 as built, S4 H1 ring, S6 composite and parity, S1 shuffle-z, S5 entropy and compression. S1 raw is redundant with S4 (ρ 0.80).

## Held-out rerun (frozen features, new injection population, host-matched nulls)

Run 11–12 Dec 2026 at the lead's instruction, with Ops's conditions (a)–(e). It ran on the Windows laptop only, as one process with BLAS threads set to 1, and nothing was added to the Apple M2 Max Mac job.
- Code: `v3/signatures/heldout_rerun.py` (stamps) and `heldout_eval.py` (evaluation).
- Results: `v3/signatures/results/heldout_summary.json` and `heldout_eval.txt`.
- The source population is recorded in `results/population_B.json`.

**Frozen.**
- The signature code in `sigs.py` is unchanged since the development run.
- The S7 classifier was NOT refitted. Its weights, standardisation and the SHA-256 of the development feature file are in `results/s7_lda_frozen.json`.

**Design (fixed before any held-out score was seen).**

Cells: 61y59, 61y61, 62y57 and 63y58, none of which supplied development positives.

**Hosts.**
- Each cell's v2 matched-host pool was used: extended, F146 kron 18.5–21, red half by F062−F146 core colour, edge-safe, ≥8" from ECLIPSE.
- The pool was split at random (seed 20261219 + cell index) into 10 injection hosts and 20 matched null hosts per cell.
- v2's own 10 held-out matched null hosts per cell were added to the nulls, giving 120 nulls.
- The positive and null hosts agree in F146 magnitude and colour:

  | | positives | nulls | KS p |
  |---|---|---|---|
  | median F146 magnitude | 20.22 | 20.09 | 0.12 |
  | median core colour | 1.35 | 1.36 | 0.29 |

- Each AUC is also reported with nearest-neighbour matching: each injection is compared with its 5 nearest nulls in standardised (magnitude, colour).

**Set B (primary): 160 new injections, 4 per host.**
- Condition (a): a different seed (20261219-based) and a different source population from development.

  | | held-out (set B) | development |
  |---|---|---|
  | source profile | **Sérsic n ~ U(0.5, 3)** | exponential, n = 1 |
  | r_e | **log-uniform 0.03–0.40"** | 0.05–0.25" |
  | q_src | U(0.3, 1) | U(0.4, 1) |
  | clumps | 0–2, total fraction 0.05–0.3 | 0–3, total fraction 0.1–0.4 |
  | colour | **L003345's measured arc SED × (λ/1.46 µm)^t, t ~ N(+0.2, 0.7)** | v2 power law N(0.8, 0.4); v3 tilt N(0, 0.5) |

- θE is inject_v3's real-like log-normal (median 0.85", σ_ln 0.4, truncated to 0.3–2.5").
- Lensed F146 is U(21.5, 25).
- Rendered with the partner cell's empirical PSF.
- Condition (d), and one deviation from it: this is the inject_v3 ECLIPSE-like route (measured L003345 SED, real-like θE, real empirical PSFs, real hosts). But the hosts are the v2 matched pool in the held-out cells, not inject_v3's top-25% host-prior hosts in the training cells, because nulls had to be host-matched in held-out cells.

**Set A: v2's 200 held-out injections.**
- These are the development population, re-rendered exactly from their truth parameters.
- They are used for ρ with v2 and for rank-sums with v2 ΔBIC.
- v2 ΔBIC for the 80 new null hosts was computed here with `v2core.process`; for v2's own 40 null hosts it was read from its records.

**Condition (c), artefact sets.** These reuse the parameters of the first 15 set-B injections per cell (60 per set):
- `art_zero`: arc flux × 0 through the identical render and inject path;
- `art_lowsn`: lensed F146 U(27.5, 28.5);
- `art_psfown`: rendered with the host cell's own PSF instead of the partner's.

Each injection host was also stamped uninjected, for the paired and leak tests.

**Condition (b):** every AUC carries a 95% CI from 1000 bootstrap resamples, resampling injections and nulls independently. Injections are clustered 4 per host (set B) and 5 per host (set A), so these CIs are somewhat narrow; the NN-matched CI holds the nulls fixed and is conditional on the null set. Host-cluster CIs, which resample hosts and nulls, are in [Post-review rescoring](#post-review-rescoring-disjoint-subset-host-cluster-cis) and supersede these.

**Development overlap (disclosed after review, M3).** 52 of the 120 matched nulls (all 40 of v2's own matched nulls and 12 of the 80 new ones) and 7 of the 40 set-B injection hosts were also development nulls, and the keep/drop selection used development AUCs against them. Set A's 40 injection hosts are the same 40 hosts as v2's matched nulls, so set A against the 120 mixes paired and unpaired comparisons. Positives, population, seed and the cells supplying positives are new; the null hosts are only partly new. Matching covers F146 magnitude and colour only, not morphology.

**Results.** Positives are set B (n=160); nulls are the host-matched nulls (n=120).
- "Host-draw offset" (called "leak" in d962b390) is the AUC of the uninjected injection hosts against the matched nulls. Hosts and nulls are a random split of one pool, so it is 0.5 in expectation by construction: it measures how this draw of 40 hosts differs from the nulls, not host-type leakage. Matching covers magnitude and colour only.
- The θE-bin values have no CIs here (bin sizes 25 / 86 / 37 / 12); the post-review section gives them with CIs.
- "Paired" is P(the injected host scores above the same host uninjected).
- ρ v2 is over set A plus nulls (n=320).

| feature | AUC B vs matched | AUC B, NN-matched | host-draw offset | paired | set A vs matched | ρ v2 | ρ v1 | θE bins 0.3–0.6 / 0.6–1 / 1–1.5 / 1.5–2.5 | s/host |
|---|---|---|---|---|---|---|---|---|---|
| S7 scattering classifier (frozen; out of claims, see S7_RETEST) | 0.742 [0.680, 0.798] | 0.760 [0.714, 0.804] | 0.578 [0.491, 0.677] | 0.775 | 0.671 [0.612, 0.726] | 0.27 | 0.31 | 0.82 / 0.74 / 0.74 / 0.62 | 0.09 |
| S5 multi-segment collapse | 0.706 [0.643, 0.761] | 0.720 [0.671, 0.767] | 0.614 [0.508, 0.710] | 0.594 | 0.666 [0.605, 0.724] | −0.01 | 0.21 | 0.78 / 0.68 / 0.74 / 0.67 | 0.13 |
| **S4 H0 tangential persistence** | **0.673 [0.608, 0.733]** | 0.672 [0.624, 0.721] | 0.497 [0.393, 0.603] | 0.606 | 0.656 [0.595, 0.713] | **0.01** | 0.15 | 0.76 / 0.64 / 0.70 / 0.65 | 0.16 |
| **S2 tangential ridge fraction** | **0.670 [0.605, 0.729]** | 0.684 [0.639, 0.728] | 0.509 [0.410, 0.611] | 0.769 | 0.685 [0.623, 0.744] | 0.33 | 0.29 | 0.64 / 0.67 / 0.68 / 0.69 | <0.01 |
| S7 tangential/radial ratio | 0.660 [0.590, 0.724] | 0.696 [0.649, 0.740] | 0.570 [0.470, 0.671] | 0.637 | 0.593 [0.525, 0.656] | 0.24 | 0.24 | 0.77 / 0.68 / 0.60 / 0.49 | 0.09 |
| S2 tangential ridge S/N | 0.625 [0.558, 0.694] | 0.650 [0.605, 0.690] | 0.512 [0.414, 0.610] | 0.756 | 0.634 [0.565, 0.695] | 0.36 | 0.25 | 0.58 / 0.63 / 0.63 / 0.65 | <0.01 |
| S5 compression | 0.525 [0.452, 0.592] | 0.525 [0.476, 0.575] | 0.410 [0.315, 0.521] | 0.569 | 0.584 [0.520, 0.644] | 0.12 | 0.18 | 0.34 / 0.53 / 0.62 / 0.58 | 0.13 |
| *v1 arc S/N* | 0.603 [0.544, 0.660] | 0.606 [0.560, 0.651] | 0.493 [0.421, 0.571] | 0.597 | 0.661 [0.609, 0.715] | 0.07 | 1 | 0.54 / 0.60 / 0.57 / 0.82 | |
| *v2 ΔBIC (set A only)* | | | | | 0.567 [0.504, 0.633] | 1 | | | ~40 |

**Rank-sum ensembles.**

On set A (v2 injections) against the 120 matched nulls, where every host has a v2 score (v2 alone: 0.567):

| ensemble | AUC [95% CI] |
|---|---|
| v2 + S2 + S4 | 0.696 [0.635, 0.753] |
| v2 + S2 + S4 + S7 | 0.713 [0.656, 0.768] |
| v2 + S2 + S4 + S5 | 0.723 [0.665, 0.775] |
| S2 + S4 (no v2) | 0.706 [0.649, 0.761] |
| S2 + S4 + S7 (no v2) | 0.718 [0.663, 0.774] |

On set B:

| ensemble | AUC [95% CI] |
|---|---|
| S2 + S4 | 0.702 [0.639, 0.761] |
| S2 + S4 + S7 | 0.742 [0.685, 0.794] |

**Artefact checks (condition c).** Each cell is the AUC against the matched nulls, with the paired value in brackets.

| feature | same 60 injections, normal | arc flux × 0 | low S/N (F146 27.5–28.5) | host's own PSF instead of partner's |
|---|---|---|---|---|
| S2 fraction | 0.693 [0.613, 0.772] | 0.488 [0.404, 0.572] (0.50) | 0.474 [0.393, 0.552] (0.47) | 0.673 [0.595, 0.751] (0.80) |
| S4 H0 | 0.582 [0.485, 0.669] | 0.365 [0.280, 0.451] (0.50) | 0.366 [0.280, 0.452] (0.48) | 0.565 [0.472, 0.665] (0.65) |
| S5 multi | 0.624 [0.549, 0.705] | 0.545 [0.459, 0.631] (0.50) | 0.540 [0.457, 0.628] (0.55) | 0.640 [0.553, 0.722] (0.58) |
| S7 classifier | 0.738 [0.659, 0.807] | 0.580 [0.498, 0.657] (0.50) | 0.578 [0.500, 0.664] (0.60) | 0.725 [0.650, 0.799] (0.83) |
| S7 ratio | 0.686 [0.603, 0.764] | 0.600 [0.520, 0.679] (0.50) | 0.591 [0.502, 0.671] (0.45) | 0.667 [0.593, 0.743] (0.62) |

How to read the artefact checks:
- **Zero flux.** The paired value is exactly 0.50 for every feature. The injected array is 0 × render, so the stamp is bit-identical to the host: this confirms only that the pipeline is deterministic. The zero-flux AUC is therefore the host baseline of these 16 hosts. For S4 that baseline is 0.365: those particular hosts sit low on S4.
- **Low S/N.** For S2 and S4 the low-S/N AUC equals the zero-flux baseline (0.474 against 0.488, and 0.366 against 0.365), and the paired values are about 0.5 (0.47, 0.48). **Neither keys on injection artefacts.** The S7 classifier's paired value of 0.60 (36/60, two-sided binomial p ≈ 0.16, 16 hosts) is not significant; the test is underpowered. Injections are noiseless, so 28th-magnitude flux is a real, tiny signal either way.
- **PSF swap.** Scores are stable: S2 changes by −0.02, S4 by −0.02, the S7 classifier by −0.01. This swaps one real empirical PSF for another, so it tests PSF-mismatch sensitivity, not injection realism.
- **Not tested:** injection realism itself (smooth, noiseless Sérsic sources against real arcs). None of these checks addresses it.

**Real lenses.** Each value is the fraction of matched nulls at or above the lens; the general development nulls are in brackets.

| lens | S2 frac | S4 H0 | S5 multi | S7 classifier | v1 |
|---|---|---|---|---|---|
| L003345 (A) | 0.26 (0.23) | 0.21 | **0.00** | 0.05 | 0.17 |
| L013749 (A), wide err cutout + own-cell 61y64 PSF (condition d) | **0.02** (0.01) | 0.17 | 0.24 | **0.01** | 1.00 |
| L013749 (A), old NPZ stamp (Gaussian PSF) | 0.03 | 0.03 | 0.03 | 0.00 | 1.00 |
| L012487 (C), ECLIPSE position | 0.42 | **0.03** | 0.24 | 0.13 | 1.00 |
| L012487 (C), catalogue host | 0.50 | **0.04** | 0.53 | 0.05 | 1.00 |

With the wide err cutout and own-cell PSF, L013749's S4 and S5 ranks fall from 0.03 to 0.17 and 0.24. Both the PSF and the err map (and the cutout) changed between the two stamps, so the drop cannot be attributed to the PSF alone. Its S2 and S7 ranks hold in both stamps. L003345 and L012487 sit in 63y64, a training cell of the S7 LDA, so their S7 ranks are not held out. Resolution is 1/120: 0.00 and 0.01 mean 0 or 1 nulls.

**Held-out verdict (supersedes the development recommendations where they differ; post-review numbers from the disjoint subset).**
1. **S2 tangential ridge fraction: KEEP.**
   - Disjoint held-out AUC 0.711 [0.618, 0.797]; against its own hosts 0.668; paired 0.742.
   - It passes all four S7-retest criteria (host-only 0.507, Δ +0.006, low-S/N paired 0.40, zero-flux 0.50). It is PSF-stable. ρ with v2 is 0.33.
2. **S4 H0 tangential persistence: KEEP as the v2-independent feature.**
   - Disjoint held-out AUC 0.632 [0.529, 0.730]; against its own hosts 0.661; paired 0.621. ρ with v2 is 0.01.
   - It passes all four retest criteria. Its paired effect is the weakest of the three.
3. **S7 scattering classifier, frozen: OUT OF EVERY CLAIM.** S7, S2 and S4 are statistically indistinguishable held out (pairwise differences cross 0 under a host-cluster bootstrap). S7 ranks first on set B but below S2 on set A (0.671 against 0.685). S7 fails the pre-stated morphology-matched retest on the low-S/N criterion (0.56, 28/50, p = 0.48: underpowered rather than a demonstrated artefact). Removing the host-profile term from its input costs 0.11 of AUC. See `signatures/results/S7_RETEST.md`.
4. **S5 multi-segment collapse: CONDITIONAL.** It shows unexplained host-sample sensitivity and has not yet been shown independent of the host draw. On set B its AUC (0.706, full set) is inflated by a favourable host draw (offset 0.61, n = 40 hosts). On the disjoint subset it is 0.681, but only 0.607 against its own hosts. Morphology-matched nulls are needed.
5. **Ensembles.**
   - S2 + S4 alone reaches 0.699 [0.612, 0.785] on set A. Adding v2's raw ΔBIC does not help (v2 + S2 + S4 0.699; difference −0.000 [−0.046, +0.046]). Use v2 through its decisions and physical checks, not its raw ΔBIC.
   - No stack is distinguishable from its best single member: S2 + S4 + S7 minus S7 alone is +0.004 [−0.068, +0.076] on set B.

## Post-review rescoring (disjoint subset, host-cluster CIs)

Added 12 Dec 2026 after the independent review (M2, M3, H1, L2, L3), instructed by Ops through the lead. No stamp was regenerated and nothing was refitted. `signatures/disjoint_eval.py` rescored the existing held-out feature file. Outputs are `signatures/results/heldout_disjoint.json` and `heldout_disjoint.txt`.

**Disjoint subset (M3).**
- 52 of the 120 matched nulls were development nulls: all 40 of v2's and 12 of the 80 new ones.
- 7 of the 40 set-B injection hosts were development nulls.
- What remains: set B is 132 injections on 33 hosts; the nulls are 68, all with v2 scores; the artefact sets are 50 pairs on 13 hosts.
- Set A's 40 hosts are all development nulls, so set A is scored against the 68 disjoint nulls and flagged.

**CIs (M2).** Host-cluster bootstrap, 2000 resamples, positives and nulls both resampled. This includes the NN-matched AUC, whose nulls are now resampled too.

| feature | set B vs nulls | NN-matched | vs own hosts (unpaired) | paired | host-draw offset* | set A vs nulls (hosts were dev nulls) |
|---|---|---|---|---|---|---|
| S2 fraction | 0.711 [0.618, 0.797] | 0.741 [0.621, 0.844] | 0.668 [0.594, 0.750] | 0.742 [0.644, 0.833] | 0.566 [0.444, 0.681] | 0.717 [0.624, 0.796] |
| S4 H0 | 0.632 [0.529, 0.730] | 0.652 [0.534, 0.762] | 0.661 [0.595, 0.728] | 0.621 [0.508, 0.727] | 0.447 [0.324, 0.566] | 0.611 [0.521, 0.696] |
| S5 multi (CONDITIONAL) | 0.681 [0.587, 0.771] | 0.705 [0.591, 0.805] | 0.607 [0.554, 0.666] | 0.621 [0.515, 0.720] | 0.590 [0.470, 0.706] | 0.649 [0.557, 0.738] |
| S7 classifier (out of claims) | 0.729 [0.639, 0.812] | 0.742 [0.619, 0.851] | 0.661 [0.587, 0.742] | 0.750 [0.636, 0.848] | 0.579 [0.464, 0.695] | 0.668 [0.568, 0.764] |
| v1 arc S/N | 0.638 [0.550, 0.724] | 0.655 [0.554, 0.751] | 0.627 [0.569, 0.684] | 0.610 [0.534, 0.686] | 0.508 [0.415, 0.607] | 0.669 [0.587, 0.746] |
| v2 ΔBIC | | | | | | 0.589 [0.501, 0.677] |

\*Host-draw offset: the uninjected set-B hosts against the matched nulls. It is 0.5 in expectation by construction (hosts and nulls are a random split of one pool). It measures how far this draw of hosts sits from the nulls, which feeds directly into the set-B AUC. It is not a measure of host-type leakage. Matching covers F146 magnitude and colour only. The morphology-matched test is in `signatures/results/S7_RETEST.md`.

Full-set host-cluster CIs (the d962b390 sets, for comparison):

| | set B vs 120 | set A vs 120 |
|---|---|---|
| S2 | 0.670 [0.592, 0.746] | 0.685 [0.623, 0.743] |
| S4 | 0.673 [0.589, 0.756] | 0.656 [0.597, 0.713] |
| S5 | 0.706 [0.630, 0.780] | 0.666 [0.604, 0.727] |
| S7 | 0.742 [0.666, 0.810] | 0.671 [0.605, 0.734] |

**θE bins (L3), set B disjoint against the 68 nulls.** The bins are small, so treat them as indicative.

| feature | 0.3–0.6″ (n = 23) | 0.6–1.0″ (n = 71) | 1.0–1.5″ (n = 27) | 1.5–2.5″ (n = 11) |
|---|---|---|---|---|
| S2 | 0.669 [0.511, 0.808] | 0.715 [0.617, 0.806] | 0.725 [0.581, 0.842] | 0.737 [0.616, 0.893] |
| S4 | 0.723 [0.535, 0.855] | 0.588 [0.467, 0.703] | 0.666 [0.509, 0.815] | 0.640 [0.382, 0.908] |
| S5 | 0.770 [0.612, 0.896] | 0.641 [0.539, 0.739] | 0.716 [0.602, 0.833] | 0.667 [0.456, 0.911] |
| S7 | 0.804 [0.642, 0.921] | 0.722 [0.620, 0.817] | 0.737 [0.607, 0.854] | 0.596 [0.455, 0.739] |

**Pairwise differences (H1), same resamples.**

| | set B vs nulls | set B vs own hosts | set A vs nulls |
|---|---|---|---|
| S7 − S2 | +0.018 [−0.079, +0.113] | −0.007 [−0.053, +0.043] | −0.049 [−0.138, +0.045] |
| S7 − S4 | +0.097 [−0.033, +0.216] | −0.000 [−0.085, +0.083] | +0.057 [−0.065, +0.187] |
| S7 − S5 | +0.048 [−0.076, +0.171] | +0.053 [−0.032, +0.140] | +0.019 [−0.101, +0.133] |

**Artefact checks on the disjoint subset (paired against own host; 50 pairs, 13 hosts; M4).**
- Zero flux is 0.50 for every feature. This is a determinism check only.
- Low S/N: S2 0.40 (20/50), S4 0.50, S5 0.52, S7 0.56 (28/50, p = 0.48). None is significant, and the test has low power.
- Own-cell PSF: S2 0.78, S4 0.58, S5 0.60, S7 0.80, consistent with the main paired values.

**Stacks (L2).** Score = sum of per-feature ECDFs over the 120 held-out-rerun nulls, a fixed transform with nothing fitted.

| stack | set B, disjoint (vs 68) | set A (vs 68) |
|---|---|---|
| S2 + S4 | 0.692 [0.592, 0.784] | 0.699 [0.614, 0.781] |
| S2 + S4 + S7 (S7 out of claims) | 0.733 [0.647, 0.818] | 0.714 [0.631, 0.789] |
| v2 + S2 + S4 | | 0.699 [0.612, 0.784] |
| v2 + S2 + S4 + S7 (S7 out of claims) | | 0.708 [0.623, 0.792] |
| v2 alone | | 0.585 [0.500, 0.672] |

Differences:
- (S2 + S4 + S7) − S7 on set B: +0.004 [−0.065, +0.077].
- (S2 + S4) − S2 on set B: −0.019 [−0.085, +0.045].
- (v2 + S2 + S4) − (S2 + S4) on set A: −0.000 [−0.043, +0.044].

**Real lenses.** Fraction of the 68 disjoint nulls at or above the lens; resolution 1/68.

| lens | S2 | S4 | S5 | S7 | S2 + S4 |
|---|---|---|---|---|---|
| L013749, wide err cutout + own-cell PSF | 0.03 | 0.22 | 0.26 | 0.00 | 0.06 |
| L003345 (63y64; S7 not held out) | 0.21 | 0.28 | 0.00 | 0.06 | 0.15 |
| L012487, ECLIPSE position (63y64; S7 not held out) | 0.38 | 0.01 | 0.26 | 0.13 | 0.13 |
| L012487, catalogue host (63y64; S7 not held out) | 0.44 | 0.04 | 0.56 | 0.06 | 0.18 |

## Prior art (searched 11 Dec 2026; arXiv IDs are those the searches returned)

| sig | closest prior art found | what is new here | what is not new |
|---|---|---|---|
| S1 | Joseph et al. 2014 PCA lens finder, arXiv:1403.1063: a polar transform about the lens makes a ring a line. Circle Hough transforms for rings and arcs, arXiv:1702.07557 and arXiv:1711.03094. Polar transforms for subhalo ML, arXiv:2607.02663 (listing UNVERIFIED) | A windowed, sloped-line search on a band-passed, err-normalised residual, with an angular block-shuffle null | The polar unwrap and the Hough/Radon idea |
| S2 | Alard 2006, astro-ph/0606757 (local elongation estimator). Seidel & Bartelmann 2007, astro-ph/0607547 (Arcfinder). Lenzen et al. 2004, astro-ph/0311554 (anisotropic diffusion). Horesh et al. 2005, astro-ph/0507454. Bom et al. Mediatrix, arXiv:1212.1799 and arXiv:1607.04644 | Hessian ridge tangentiality relative to the fitted host centre, used as a galaxy-scale residual feature | Elongation and ridge arc detectors (cluster scale) are about 20 years old |
| S3 | Gavazzi et al. 2014 RingFinder, arXiv:1403.1041 (two-band difference imaging). Chan et al. 2015 CHITAH, arXiv:1411.5398 (colour separation of lens and arc) | A colour-agnostic five-band per-pixel product statistic | Multi-band residuals are standard; ours failed |
| S4 | No strong-lens application found. Persistent homology in weak lensing, Heydenreich et al., arXiv:2007.13724; persistent homology plus a CNN for gravitational waves, arXiv:1910.08245 | H0 persistence weighted by tangential elongation, and an H1 ring bottleneck about the host, on lens residuals. We found no published strong-lens use (arXiv metadata and web search; ADS full-text search incomplete). Nearest relatives: DRUID persistent-homology source detection, arXiv:2410.22508, and superlevel-set arc shape moments, arXiv:0712.3063 | Union-find persistence is textbook. As built, S4 is H0 persistence weighted by elongation, so the methodological novelty is thin |
| S5 | Warren & Dye 2003, astro-ph/0302587 (semi-linear inversion). Chan et al. 2015 CHITAH, arXiv:1411.5398 (source-plane χ² of the mapped image positions). Sonnenfeld et al. 2018 YATTALENS, arXiv:1704.01585 | A fit-free grid search for source-plane collapse of separate pixel segments, as a cheap feature | Source-plane consistency is CHITAH's idea and older |
| S6 | Surface-brightness conservation and parity: review arXiv:2405.03397 and cluster lenses arXiv:1202.0185. Opposite-parity rejection, arXiv:1811.09152. Counter-image modelling in YATTALENS, arXiv:1704.01585. Our own `v3/ports/parity.py` | A forced counter-image score for every host | Every ingredient is known. It performed at chance |
| S7 | **Hartley et al. 2017, arXiv:1705.08949** (Gabor filter bank on polar-transformed stamps plus an SVM: the key precursor). Cheng, Ting, Ménard & Bruna 2020, arXiv:2006.08561. Cheng & Ménard, arXiv:2103.09247. Radio morphology, arXiv:2403.03016. Euclid preparation LXVII, arXiv:2409.07528 | Only the multi-layer scattering cascade on the polar-unwrapped residual. We found no strong-lens scattering-transform paper (arXiv metadata and web search; ADS full-text search incomplete). No ablation shows that the 48 second-order coefficients add anything over the 12 first-order ones, so no gain from the cascade is claimed | The transform itself, and wavelet features on polar stamps (Hartley 2017). The training-free tangential/radial ratio is essentially Hartley's first-order oriented-wavelet energy |

## Reproduce

S is the scratchpad. Run with `OMP_NUM_THREADS=1` and from `v3/signatures/`.

```
python build_plan.py --v2work S/v2work --S S --out S/sigwork/plan.json      # then counts were reduced (extra_inj 60; extra nulls 30 held-out, 15 other; v2 held-out injections removed)
python stamps.py --plan S/sigwork/plan.json --out S/sigwork/stamps --cache S/v2work
python stamps_npz.py --npz S/bright_cutouts/review/054m53x61y64/054m53x61y64_2.npz --key EUCL-DR1-L013749:npz --cell 054m53x61y64 --dx -0.0452880859375 --dy -0.137786865234375 --cache S/v2work --out S/sigwork/stamps --v2 457.157
python eval_sigs.py --stamps S/sigwork/stamps --feat S/sigwork/features.jsonl --out S/sigwork/summary_all.json
python test_sigs.py
```

Held-out rerun and post-review rescoring (same conventions; the stamps and feature files live in the scratchpad, outside the repo, so the input hashes are recorded here):

```
python heldout_rerun.py --out S/sigwork/stamps_ho --cache S/v2work --data S/data --v2work S/v2work       # sets B and A, matched nulls, artefact sets
python heldout_rerun.py --l013749 --out S/sigwork/stamps_ho --cache S/v2work --S S                       # L013749, wide err cutout + own-cell PSF
python heldout_eval.py --stamps S/sigwork/stamps_ho --feat S/sigwork/features_ho.jsonl --dev-feat S/sigwork/features.jsonl --lda results/s7_lda_frozen.json --out results/heldout_summary.json
python disjoint_eval.py --feat-ho S/sigwork/features_ho.jsonl --dev-feat S/sigwork/features.jsonl --lda results/s7_lda_frozen.json --out results/heldout_disjoint.json
python s7_retest.py --stage cells --S S --out S/sigwork/s7rt
python s7_retest.py --stage eval  --S S --out S/sigwork/s7rt      # featurisation cache rows.jsonl only
python s7_retest.py --stage eval2 --S S --out S/sigwork/s7rt      # the reported S7 retest (results/S7_RETEST.md)
python test_sigs.py                                                # pytest is not installed in this venv; the tests run as a script
```

Input SHA-256: `features.jsonl` d319244876067f7a6d87a41219fa4476efb3db1bf065fc144768f773f6eb7138; `features_ho.jsonl` 8fb1ff34ef577425f099275421747124a8087bcfcb3313da864bbf346a533880; `results/s7_lda_frozen.json` 075c5c539b362be141dd0afdf7b39ae35538896c520e21c6a198631fe03a9866.
