# Frontier prototypes B1 and B2: predeclared tests and pass criteria (12 Dec 2026)

Instructed by Ops (new work from Josh, 12 Dec). Source ideas: AISM
`02_projects/astro-imaging/roman-fullfield-lens-search-20261211/FRONTIER_IDEAS_2026-12-11.md`, section B1 and B2.
Status: PROTOTYPES, not results. Nothing here is a discovery claim. Every novelty claim is UNVERIFIED until a
literature check confirms it.

The 03:15Z design workers (section D of the ideas file) left nothing: no `designs/` folder in AISM, and no file in
the repo or AISM written between 02:30Z and 09:00Z on 12 Dec relates to B1 or B2. Nothing to reuse.

This file is fixed before any B1 or B2 run. A change after the first run is recorded below as an amendment with its
reason and time, and results are reported against the original criteria too.

## Shared rules

- **Host and data.** Windows laptop only. Only data already on disk:
  - the 7 cells with all 5 bands on disk (054m53x60y62, 61y61, 61y65, 62y57, 62y63, 63y57, 63y64) under the
    scratchpad `data\` folder;
  - existing NPZ cutouts (for L011565 in cell 59y62, whose coadd was deleted after scoring).
  No downloads, no Apple M2 Max Mac jobs, no network use.
- **Resources.** The CNN windows and the v2 recompute come first.
  - Each worker: at most 4 GB RAM resident, at most 4 threads (set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
    `OPENBLAS_NUM_THREADS`), below-normal process priority.
  - At most 3 GB of new disk under `<WORKDIR>\frontier\<B1|B2>\`.
  - Stop and report if C: free space falls below 22 GB.
- **Files.** Read-only use of downloaded data, run with `python -I`. Never delete anything; code goes in the repo
  under `frontier/B1/` or `frontier/B2/`, uncommitted, for the lead.
- **Splits.** Every calibration/held-out split is made by a seeded function written before the run. The held-out
  set is scored once, after the threshold or model is frozen; the freeze record (sha256 of the frozen parameters)
  is written before the held-out scoring.
- **Injections.** Lensed arcs come from the existing injector (`v2/inject_v2.py` or `v3/inject_v3.py`: SIE plus
  shear, Sérsic source, θE 0.5–2.5″, source magnitudes 21.5–25) into real host galaxies, using the PSF the injector
  already uses. Real-like recall (the v3 measure) is reported separately from simulation recall.
- **Uncertainty.** Rates carry Wilson 95% intervals; small-number counts are stated as counts.
- **Report.** Each idea ends as one of: PASS (prototype result), MEASURED NEGATIVE (prototype result that failed
  its criteria), or DESIGN AND FEASIBILITY ONLY (if the tests could not be run by Sun 13 Dec 18:00 UTC). An
  independent adversarial review accepts the report before anything enters the Monday pack.

## B1: discovery from what the model can't explain

**Method (to be built).** For each 512 × 512 px patch, fit a forward model of every detected source (Sérsic
profiles convolved with the cell PSF, all bands jointly), with noise from the coadd's error array. Then score the
normalised residual for unexplained structure: connected residual excess that is coherent across bands. Score each
host galaxy (the same host list the v1/v2 search uses for that cell) by the strongest unexplained structure within
3″ of it. The score is fixed in code before T1.

**Data split.** Patches from the 7 cells. Patches containing a catalogued lens within 10″ are excluded from the nulls.
- Calibration: cells 60y62, 61y61, 62y57.
- Held-out: cells 61y65, 62y63, 63y57, 63y64.

**Tests.**
- **T1 False-flag rate on nulls.** Freeze the threshold on calibration hosts at the 99th percentile of host scores
  (target 1% per host). Measure the per-host false-flag rate on the held-out hosts.
  - Pass: the measured rate is ≤ 2% and its Wilson upper bound is ≤ 4%.
- **T2 Injection recall.** At least 200 injections into held-out hosts, scored at the frozen threshold.
  - Pass: recall ≥ 50% for the bright subset (arc S/N ≥ 20), reported with a Wilson interval.
  - Recall for all injections, and by θE bin, is reported without a pass bar.
- **T3 Known lens.** Score L011565 (054m53x59y62_46) from its existing NPZ cutout among the other hosts in the
  same cutout cohort.
  - Pass: it ranks in the top 5% of that cohort.
  - It is one object, so the rank is stated as an anecdote, not a rate.
- **T4 Added value (report only).** On the T2 injections, compare B1 recall with v2.2 ΔBIC recall at the same
  per-host false-flag rate. Report the overlap: B1 hits that v2 missed, and v2 hits that B1 missed.

**Outcome rule.** PASS needs T1, T2 and T3 all passing. Otherwise the result is MEASURED NEGATIVE, with each failed
test named.

## B2: detection-free population inference

**Method (to be built).** Choose a field-wide summary statistic of host-centred residuals over all hosts in a
field, for example the distribution of tangential arc-like residual excess binned by host brightness. Build mock
fields from real held-out hosts with lenses injected at known rates. Fit a simulation-based estimator (ABC or a
regression on summaries) mapping the summary to:
- the number of lenses N, or the rate per host;
- the mean of the θE distribution (lognormal, fixed width).

The summary and estimator are fixed in code before the calibration mocks are scored.

**Data split.**
- Training mocks: hosts from cells 60y62, 61y61, 62y57.
- Evaluation mocks: hosts from cells 61y65, 62y63, 63y57, 63y64.
- Injection rates: r ∈ {0, 0.5, 1, 2, 5}% of hosts; at least 20 evaluation mocks per rate, each with fresh injection
  draws.

**Tests.**
- **T1 Calibration.** Across all evaluation mocks with r > 0:
  - Pass: the 68% interval covers the true N in 60–76% of mocks.
  - Pass: the median of (N̂ − N)/σ lies within ±0.5.
- **T2 Null.** At r = 0, the 95% interval excludes zero in at most 10% of mocks.
- **T3 Power.** At r = 2%, the 95% interval excludes zero in at least 50% of mocks.
  - The power at 0.5% and 1% is reported without a pass bar.
- **T4 θE (secondary, report only).** Coverage of the 68% interval for the mean θE in mocks with r ≥ 2%.
- **Real field.** Only after T1–T3 have run: apply the frozen estimator to the 7 real cells and report N ± σ (or an
  upper limit) as UNVERIFIED prototype output. Expected real rates are around 1e-3 per massive galaxy, so an upper
  limit is the likely honest outcome. The real-field number is stated with the test outcome, not on its own.

**Outcome rule.** PASS needs T1, T2 and T3 all passing. Otherwise the result is MEASURED NEGATIVE, with each failed
test named.

## Limits stated in advance

- 7 cells only (about 0.5% of the full Roman field), because only these coadds remain on disk.
- The injections inherit the simulation's realism limits (the same as v2/v3/CNN), so injection recall is not
  real-lens recall.
- L011565 is the only known lens available, so T3 for B1 is anecdotal.

## Amendments

- **B2-A1 (worker frontier-B2, 12 Dec, training-cell rerun finished by 19:08Z per the `bank2_*` file times;
  training cells only, before the freeze).** The first per-host statistic gave
  N̂ = 0 even at a 5% rate in a training smoke test. It was changed: the arc's curvature must be centred on the host,
  the score bins were refitted on training data, and a free null-level nuisance term was added. Tests, splits, rates
  and bars were unchanged. Recorded in `B2/DESIGN.md`.
- **B2-A2 (worker frontier-B2, before any held-out scoring).** Freeze v1's fallback ("take the largest systematic
  term") picked the worst leave-one-cell-out value. It was changed to "the value closest to the targets", giving
  S_SYS 0.5 instead of 1.0. Freeze v2 was written at 2026-12-12T20:01:03Z, sha256 ddf66c24…be83. v1 is kept as
  `B2/FREEZE_v1_superseded.json` (0db47967…f9c).
- Neither amendment changes the predeclared bars. B2 failed them as amended (T1 and T2): see `B2/RESULTS.md`.
- **B1-E1 (lead, 13 Dec; an operational event, not an amendment to tests or bars).** A host crash (Claude app restarts at about 00:32Z and 01:46Z) stopped B1 during T4 (report only), with 63 of 650 jobs done. T1, T2 and T3 had already completed. T4 resumes from its own output once C: free is back above the 22 GB stop; it was 19.2 GB at 01:50Z. Resumed at 01:54Z, with C: at 30.8 GB free, under the same limits and a disk and memory guard. No threshold, split or bar changed. See `B1/RESULTS.md`, T4.
