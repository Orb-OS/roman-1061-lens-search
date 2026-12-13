# B1 results: discovery from what the model can't explain

**Outcome: MEASURED NEGATIVE.** T2 fails (bright-arc recall 0 of 249) and T3 fails (L011565 ranks 16 of 67). T1
passes. This is a prototype result. It is not a discovery claim, and no host scored here is a lens candidate.

Instructed by Ops for Josh. Built and run by worker frontier-B1 on the Windows laptop, 12–13 Dec 2026, under
`frontier/PREDECLARATION_B1_B2.md` (dd531bed, sha256 e901a36ca377d88a83e54ac4349f88fc4e6d8648e50d53f0e307e1858a6b8374).
The tests, splits and bars are unchanged, and there are no amendments. The design is in `DESIGN.md`. Independent
adversarial review: ACCEPT WITH CHANGES (review-B1, 13 Dec; `REVIEW_B1.md`, sha256 8bb1b892…1b61). Changes F3–F10 applied;
no outcome number changed.

## Freeze

The threshold was frozen on the calibration cells before any held-out scoring.

| item | value |
|---|---|
| threshold T (host score; flag if > T) | 7910.83, the 99th percentile of 1578 calibration hosts |
| calibration hosts | 1578 scored, 56 edge, 22 in 1 lens-excluded patch (60y62 tile 9,9) |
| calibration flag rate at T | 1.01% |
| freeze record | `<WORKDIR>\frontier\B1\freeze_B1.json`, written 2026-12-12T20:35:08Z |
| freeze record sha256 | e08e0a6f8b9fb5518f0959f7236e81bbeb5ac4be6f2d60168f12739e0fc47391 |
| frozen parameters + threshold sha256 | 60f9b16c015eec211faf6b06d154ea3af0da37b9dda78ecc9d98a0a4fc7b433b |
| B1 params sha256 (`b1core.params_sha256`) | c2e7fa2bb72b40c8af7b834a567a01ab628aaff36231e9d6f048eef825457a6b |
| code at freeze, unchanged at evaluation | b1core.py 103f296c…6269, b1split.py aac86563…e95e, run_b1.py 930cc97e…bbb4 |

The held-out scoring started at 20:35:15Z, after the freeze record.

## Tests

| test | number | interval | predeclared bar | result |
|---|---|---|---|---|
| **T1** per-host false-flag rate, held-out | 6 / 1383 = 0.43% | Wilson 95% 0.20–0.94% | ≤ 2% and upper ≤ 4% | **PASS** |
| **T2** recall, bright subset (arc S/N ≥ 20) | 0 / 249 = 0% | Wilson 95% 0–1.5% | ≥ 50% | **FAIL** |
| **T3** L011565 rank in its cutout cohort | rank 16 of 67 (score 486; no ties) | one object: an anecdote | top 5% (rank ≤ 3) | **FAIL** |
| **T4** added value against v2.2 ΔBIC (report only) | see T4 below | | no bar | reported |

### T1 detail

- **Held-out set.** 1383 hosts from 400 patches.
  - 42 edge hosts were excluded, and 38 hosts in 8 lens-excluded patches (all in 63y64, round the ECLIPSE lenses
    there).
- **Flags per cell.** 61y65 3/303, 62y63 0/333, 63y57 0/373, 63y64 3/374.
- **The 6 flagged hosts.** 61y65 574, 1090 and 4691, and 63y64 3, 11 and 16.
  - Their strongest residual sits at 1.6–2.0″ (recomputed by the reviewer: 1.63–2.04″).
  - From the residual pattern they look like model failures of bright, large galaxies (UNVERIFIED: their magnitudes
    were not checked).
  - None is treated as a candidate.
- **Score quantiles.**

  | set | 10% | 50% | 90% | 99% |
  |---|---|---|---|---|
  | held-out | 104 | 362 | 1922 | 6287 |
  | calibration | 109 | 407 | 2348 | 7911 |

  The held-out 99th percentile sits below T, which is why the held-out rate (0.43%) is below the 1% target.

### T2 detail (simulation set: 250 injections, 50 at each θE)

- **Recall.** 0 at every θE. Each bin is 0/50 with a Wilson upper bound of 7.1%. All simulation injections give
  0/250 (upper 1.5%).
- **Real-like set (v3 measure, reported separately).** 0/100 (upper 3.7%).
- **Arc S/N.** The 5th, 50th and 95th percentiles of the matched-filter arc S/N are 48, 259 and 1204. 249 of 250
  injections are in the bright subset (S/N ≥ 20).
  - The predeclared bright subset is therefore almost the whole set.
  - This S/N is an ideal matched-filter value (defined in DESIGN.md). After the forward model absorbs part of
    the arc (see the diagnostics), the residual segment carries much less.
- **Injected-host scores.** The 10th, 50th and 90th percentiles are 152, 402 and 1214, against T = 7911.

**Diagnostics** (`b1diag.py`, written after T2, report only; they change no test):

| measure | simulation set | real-like set |
|---|---|---|
| AUC, injected-host score against all held-out null hosts | 0.52 | 0.54 |
| injected score above the same host's null score | 68% of hosts (median +16) | 69% (median +48) |
| Spearman, score against arc S/N | −0.07 | 0.03 |

- B1 reacts to an injected arc a little: the score rises in about two thirds of hosts.
- Two things keep the rise small.
  - First, the forward model absorbs bright arcs: an arc is detected on the stack and fitted by its own Sérsic
    components (DESIGN.md, known weaknesses). A reviewer spot check on calibration patch 060y62 (4,4) found that
    refitting removed about 80–85% of a 22 mag arc's score, and less for fainter arcs. That is why brighter arcs do
    not score higher (Spearman −0.07).
  - Second, the score scale is set by real-galaxy misfits (bulge and disc structure, spiral arms, satellite or spike
    streaks, halo light), which fix T at 7911. The median paired rise (+16) is about 20× below a typical null host
    score and about 500× below T.
- So, as built, the score carries almost no information about the arc (AUC 0.52).
- **Ceiling.** Even if the model absorbed none of an arc, the arc alone would score about 2 × its arc S/N (reviewer
  spot check, 6 arcs on one calibration patch; approximate). The brightest injection (S/N 2749) would then score about
  5500, and the median (S/N 259) about 550, against T = 7911. T2 would fail even with perfect modelling, because the
  threshold is set by real-galaxy misfits.
- Caveat on the paired figure: the null and injected runs fit slightly different sets of neighbour sources (only
  sources in reach of the scored hosts are fitted). Part of the paired difference is that procedural noise and not
  the arc. No zero-flux control was run.

### T3 detail

- **Cohort.** The 67 non-empty v1-flag review cutouts in `mac1_cutouts/review`, across 18 cells. Two NPZs are empty
  (22 bytes) and were skipped: 56y66_128 and 63y65_97.
- **L011565 (054m53x59y62_46).** Score 486, rank 16. The cohort's top scores were 61y64_73 (1208), 58y56_21 (1160)
  and 59y62_56 (780).
- **Cross-check.** The 439 px ECLIPSE cutout with err arrays scores 434. This is consistent, and it is not the T3
  number.
- **How the cohort was scored.** These cutouts are 167 px (9.2″) with no err arrays. Every cohort member was scored
  the same way:
  - the noise is the robust scatter of pixels beyond 3.5″;
  - the PSF is a Gaussian at the cell's recorded FWHM;
  - sm_ratio is the 0.58 default.
- **Threshold.** L011565 is not above the frozen threshold either (486 against 7911).
- **Cohort choice.** The cohort is the v1-flag review set, which was already selected for residual-like structure.
  It is a harder comparison than random hosts, and it is our reading of "the same cutout cohort". Rank 16 against a
  pass of rank ≤ 3 leaves a wide margin.

### T4 (report only): B1 against v2.2 ΔBIC at the same per-host false-flag rate

**Complete (13 Dec, 03:08Z; recorded by the lead, instructed by Ops; independently reviewed: REVIEW_T4.md, ACCEPT WITH CHANGES, sha256 562a27a5…302b, changes C1–C7 applied).** At the same per-host false-flag rate as B1 (0.43%), the v2.2 one-fit ΔBIC recovered 18 of 250 simulated injections: recall 7.2%, Wilson 4.6–11.1%. B1 recovered 0 of 250 (0–1.5%), as in T2. Because B1 recovered none, b1_only is 0 whatever v2.2 does (v2_only 18, both 0). **T4 adds no evidence beyond T2:** it only confirms that the same injections are partly recoverable by v2.2 at a matched false-flag rate. The outcome stays MEASURED NEGATIVE.

| T4 quantity | Value |
|---|---|
| Injections scored by v2.2 | 350 of 350 (0 errors); 250 simulated injections compared, as in T2 |
| Null hosts scored by v2.2 | 277 of the 300 seeded |
| v2.2 one-fit threshold matched to B1's rate | ΔBIC 5582 (`numpy.quantile` interpolates between the 2nd and 3rd highest nulls, so 2/277 = 0.72% sit above it; 1/277 = 0.36% would be nearer to 0.43%). Recall is 18/250 with 1 null above the threshold and 17/250 with none. |
| v2.2 one-fit ΔBIC recall | 18/250 = 7.2% (Wilson 4.6–11.1%); the 18 score 122–1155 under B1, against B1's bar of 7911 |
| B1 recall at its frozen threshold | 0/250 (Wilson 0–1.5%) |

- **The 23 null hosts not scored.** t4_v2.py's `window_task` returns nothing when the v2 window does not fit inside the cell, and `run_pool` skips those silently. The 23 hosts are B1-non-edge but sit 46–111 px from the cell border, inside the v2 window half-width W = 113 (verified host by host from the catalogue and image shapes in REVIEW_T4.md). No scored host would have been refused. Small bias: the null sample leaves out border hosts (7.7% of the sample). The run ended normally with no traceback (t4_resume.err is empty). The guard logged "root exited" at 03:08:52Z, not a stop.
- **The matched threshold is coarse.** With 277 nulls, a 0.43% rate is about 1.2 hosts, so the matched v2 threshold rests on 2 null hosts above it. A modest change in the null sample would move it. The recall comparison (18 against 0) does not depend on that precision. T4 scored one `v2core.process` fit per host with checks off, as predeclared: no gated cascade, no D7 ensemble. So 5582 is not comparable to the D8 bar (T = 5000 on the D7 ensemble median), and 7.2% is the recall of the one-fit score, not of the production cascade. Nulls and injections were scored the same way, so the matched-rate comparison holds.
- **Files:** t4_v2.jsonl sha256 d917876a…ec0ce (627 lines: 350 injections and 277 nulls, no duplicates). results_B1.json after evaluation, sha256 8bb53931…bb6b: T1–T3 entries are identical to the pre-T4 copy (results_B1.T1-T3_final_20261213.json, 9ddd4be3…61a3), and T4 is added. Peak working set of the T4 tree was 2847 MB (guard reading) at 3 workers, under the 4 GB guard. C: free never fell below 24.8 GB (min 24.76; memlog_t4resume.csv).

**Earlier record: interrupted by a host crash, then resumed.**

- **What happened.** The Claude desktop app on the Windows laptop crashed and restarted at about 00:32Z and again at about 01:46Z. That ended every child process, including the B1 chain.
- **How far T4 got.** The last write to t4_v2.jsonl and t4.log was at 00:29:14Z: 63 of 650 jobs done (350 v2 injections, then 300 held-out null hosts). The chain log has no "t4 done" line. T1, T2 and T3 had finished at 22:31Z, 00:00Z and 00:04Z, before the crash, with exit code 0.
- **Effect on the outcome: none.** T4 is report-only and has no bar. The outcome rests on T1–T3, which completed before the crash.
- **Held-out data.** T4 reads only the frozen model, the injection plan and the held-out null records already scored under T1. It changes no threshold and no T1–T3 number.
- **Restart.** t4_v2.py resumes from its own output, skipping jobs already in t4_v2.jsonl. At 01:50Z C: had 19.2 GB free, below the predeclared 22 GB stop, so no restart was made then. At 01:54Z C: had 30.8 GB free; the reboot had cleared space and nothing was deleted. T4 was then resumed from 63 of 650 jobs, with the same code and arguments, below-normal priority, 3 single-thread workers and OMP, MKL and OpenBLAS limited to 1 thread. The 63 lines were valid JSON, and a copy was kept before the resume (t4_v2.before_resume_20261213.jsonl, sha256 e93dfdea…ceac). A guard script (t4_guard.ps1) logs memory and disk every 20 s to memlog_t4resume.csv, and stops T4 if C: falls below 22 GB or memory exceeds 4 GB.
- **Estimated time once restarted.** About 2.5 jobs a minute on 3 workers, so about 4 h for the 587 jobs left.
- **If T4 is not done in time.** The pack reports T4 as "not completed (host crash; disk floor)". The outcome stays MEASURED NEGATIVE either way.

## Outcome rule

PASS needs T1, T2 and T3. T2 and T3 fail, so the outcome is **MEASURED NEGATIVE**, with T2 and T3 named as the
failed tests.

## Limits

- **Data.**
  - 7 cells, about 0.5% of the field. 2961 null hosts scored: 1578 calibration and 1383 held-out.
  - Injections inherit the simulation's realism limits (as v2, v3 and the CNN do), so injection recall is not
    real-lens recall.
  - L011565 is one object.
- **The forward model is a prototype.**
  - Bright sources (peak S/N ≥ 30) get a bulge plus exponential disc; all other sources get one Sérsic.
  - Fits are short: 12 iterations, then 6 on refit and in pass 2. A check on the smoke patch with 40 and 20
    iterations moved the 4 host scores by −22% to +11%, with no systematic drop. Convergence is not the limiting
    factor.
  - Stamps are capped at 80 px, so the outskirts of the largest galaxies are not modelled.
- **The score has no lensing prior.** That is by design: it is "what the model can't explain". Every real-galaxy
  misfit competes with the arc. A lensing-shaped score, such as tangential arcs or a counter-image, would be a
  different idea from B1.
- **Design iterations.** These were made on one calibration patch before the calibration run (DESIGN.md). One of
  them, the exploratory injection on that patch, already showed injected scores of the same order as null host
  scores.
- **Arc S/N definition.** The predeclaration gives no definition. Ours is the ideal matched-filter S/N, so nearly
  every injection counts as bright. A stricter definition would not change T2: recall is 0 at every S/N.
- **Edge and lens rules.**
  - Edge hosts (< 90% valid in 0–3″) are excluded from the counts.
  - Lens exclusion is patch-level, for a catalogued lens within 10″ of the patch core. The VizieR part of the
    known-lens list is unreachable, so the exclusion covers ECLIPSE and SIMBAD only (UNVERIFIED for VizieR).
- **Injection PSF.** inject_v2 defines a partner PSF only for 63y64 among the held-out cells, so 264 of 350
  injections used the host cell's own PSF (`psf_partner` in t2_injections.jsonl); only 86, all in 63y64, used a
  partner PSF (60y62). This is the injector's own behaviour, as predeclared. A matched PSF makes an arc easier to
  absorb, not harder to see, and cannot change the outcome (see Ceiling).
- **Cohort PSF and noise.** The T3 cohort uses a Gaussian PSF and noise from the cutout's own sky, not the cell's
  empirical PSF. The cell coadd for 59y62 was deleted after scoring.

## UNVERIFIED

- Any novelty of the B1 idea. No literature check was done.
- The VizieR part of the known-lens list.
- The real-like θE distribution (inherited from v3).
- The arc S/N in absolute terms (the correlated-noise factor f is applied as a simple divisor).

## Resources

- **CPU.** At most 3 worker processes of 1 thread each, plus the loader. All at below-normal priority, with OMP, MKL
  and OpenBLAS limited to 1 thread.
- **Memory.**
  - Loader peak 3.06 GB, only during cell loading, with no workers alive.
  - Worker peak 0.90 GB.
  - Highest concurrent total sampled every 20 s from 19:46Z: 3.19 GB.
- **Disk.** About 50 MB of new files under `<WORKDIR>\frontier\B1\`. C: free stayed between 26.2
  and 27.9 GB during the T1–T3 runs, above the 22 GB stop (19.2 GB after the crash; see T4).
- **Rules.** No network, no downloads, no deletes, no installs, no Apple M2 Max Mac, no git actions.
