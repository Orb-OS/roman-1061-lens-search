# B2 design: detection-free population inference (PROTOTYPE)

Instructed by Ops for Josh, 12 Dec 2026. This note follows `frontier/PREDECLARATION_B1_B2.md` (sha256
`e901a36c…8374`), section B2, without change: its split, rates, tests and pass bars are used as written. Nothing here
is a discovery claim.

## Hosts

- **Host list per cell:** the v1 list, `cell.select_hosts` (F146 kron AB 15–22, `is_extended`), with the 4″ cutout
  fully inside the cell.
- **Mock pools** also drop:
  - hosts whose statistic could not run (edge or gap);
  - hosts within 8″ of a catalogued lens. The list is `field_controls.load_known`: ECLIPSE (all grades) plus SIMBAD
    lens types. Its VizieR part is UNVERIFIED, because that query failed when the list was built.
- **Split, as predeclared:**
  - training cells: 054m53x60y62, 61y61, 62y57;
  - evaluation cells: 61y65, 62y63, 63y57, 63y64.

## Per-host statistic (reused code, not rewritten)

The input is the host's 4″ cutout of the F106/F146/F158 inverse-variance stack. The stack is built with the
`cell.Cell` recipe; `b2core.LightCell` loads only those three bands.

1. `lenscore.host_model` fits the host: ring-wise harmonic fit with one-sided clipping.
2. `cell.smoothed_snr` turns the residual into an S/N map: PSF-sized smoothing and normalisation by robust scatter.
3. `lenscore.find_arcs` segments the map.
4. `criteria.passes_geom` keeps tangential, arc-like segments: radius 0.4–3″, azimuth ≥ 25°, elongation ≥ 2.5,
   misalignment ≤ 25°.
5. Each surviving segment's features and `lenscore.counter_image` S/N are cached:
   `base2_<cell>.npz` + `base2_<cell>_segs.json`, and the injection results.

The host's statistic is (A, R): the integrated S/N and radius of its strongest geometry-passing segment whose
fitted curvature centre lies within 1 × the arc radius of the host centre. A = 0 if there is no such segment. No
per-host S/N threshold is applied.

The curvature-centre rule was chosen on training cells only (`explore_features.py`). That look already showed the
problem:
- the null rate of such segments varies about threefold between training cells (9%, 13%, 25%);
- lensed bank hosts reach only 24–49%, because most arcs at F146 21.5–25 do not leave a residual segment.

So low power was expected before any held-out cell was scored.

## Field summary statistic

The summary counts all hosts of the field in a 2-D histogram:
- host brightness: F146 kron AB in [15, 20.5) or [20.5, 22];
- statistic bin: A = 0, or A in (0, 120], (120, 400] or > 400, crossed with R in [0, 0.9), [0.9, 1.5) or [1.5, 3]″.

That makes 2 × 10 bins. The A edges were set from training data. There is no candidate list and no per-host
decision.

## Estimator (simulation-based, likelihood on summaries; `estimator.py`, frozen by `FREEZE.json`)

Expected counts per bin are:

λ[m,k] = (M_m − N_m)·q0[m,k](α) + N_m·q1[m,k](μ), with N_m = N·M_m/M.

- **q0** comes from the training-cell null hosts, using Jeffreys-smoothed counts.
- **α** is the field's own null-tail level, a free nuisance. Every A > 0 null bin is multiplied by α, and the A = 0
  bin takes the rest. α runs from 1/3 to 3, flat in log, and is profiled out.
- **q1(μ)** comes from the training injection bank: 4 injections per training-pool host, with θE log-uniform on
  0.5–2.5″. The bank is importance-reweighted to lognormal(μ, σ_ln = 0.4), truncated to 0.5–2.5″, separately for
  each brightness bin.
- **Likelihood:** a moment-matched negative binomial for each bin. Its variance is λ, plus the training uncertainty
  in q0 and q1 (bank effective sample size), plus (S_SYS·null)².
- **Estimates:** profile likelihood on an (N, μ) grid. N runs from 0 to max(0.15M, 20) in 300 steps (step ≥ 0.1);
  μ runs from 0.5 to 2.0 in steps of 0.05.
  - N̂ is the argmax.
  - The 68% and 95% intervals are where 2ΔlnL ≤ 1 and ≤ 3.84 (N ≥ 0).
  - σ is the half-width of the 68% interval.
  - "The 95% interval excludes zero" means 2ΔlnL(N = 0) > 3.84.
- **θE:** μ is profiled over N and α. The reported mean θE is the mean of the truncated lognormal at μ; this is
  monotone, so its interval coverage equals the coverage for μ.
- **S_SYS** is the only constant tuned by a rule. It is chosen on training cells only, by leave-one-training-cell-out
  mocks (`train_and_freeze.py`):
  - q0 and q1 come from two training cells, and the mocks are built from the third;
  - there are 30 mocks at each of the rates 0, 1, 2 and 5%;
  - the choice is the smallest value in {0, 0.1, 0.2, 0.3, 0.5, 0.75, 1} whose pooled null exclusion rate is ≤ 5%
    and whose 68% coverage is ≥ 68%; if none qualifies, the value minimising max(null − 5%, 0) +
    abs(coverage − 68%), ties to the smaller (amendment B2-A2; v1 used "the largest").

## Mock fields (seeded, `mocks.py`)

- **Evaluation mock (r, j):** seeded with SeedSequence(20261213, rate index, j).
  - M = the size of the pooled evaluation host list. M slots are drawn with replacement (bootstrap) from that pool.
  - N = round(r·M) distinct slots receive a lens.
  - The mock's θE median is μ_j ~ U(0.7, 1.4)″. Each lens has θE ~ lognormal(μ_j, 0.4), truncated to 0.5–2.5″.
  - Every lens is a fresh `inject_v3.draw`, rendered by `inject_v2.render`:
    - SIE plus shear;
    - an exponential source with 0–3 clumps;
    - source F146 AB U(21.5, 25);
    - the L003345 SED with tilt;
    - the empirical PSF of a different cell in the same split (`b2core.PSF_PARTNER`), injected into the real host's
      coadd pixels through the stack weights.
- **Mock counts:** rates {0, 0.5, 1, 2, 5}%, with 50 evaluation mocks per rate (the predeclared minimum is 20).
- **Training bank:** K = 4 injections per training-pool host, seeded with SeedSequence(1212, cell index, host index,
  k).
- **Freeze order:** `run_cell.py` refuses an evaluation cell until `FREEZE.json` exists. Held-out baselines and
  injections are computed only after the freeze.

## Tests (as predeclared)

- **T1:** 68% coverage across all r > 0 evaluation mocks (pass if 60–76%), and the median (N̂ − N)/σ (pass if
  within ±0.5).
- **T2:** at r = 0, the 95% interval excludes zero in at most 10% of mocks.
- **T3:** at r = 2%, the 95% interval excludes zero in at least 50% of mocks. Power at 0.5% and 1% is also
  reported.
- **T4:** 68% coverage for the mean θE at r ≥ 2% (report only).
- **Real field:** after T1–T3 have run, the frozen estimator is applied to the 7 real cells, combined and per cell.
  The training cells are in-sample for q0 and q1. The result is UNVERIFIED prototype output.

## Pre-freeze history (stated for the record)

1. A first version used the strongest geometry-passing segment without the curvature-centre condition, with A bins
   at 15 and 60.
2. A smoke test of that version on training mocks returned N̂ = 0 even at 5%, and the A bins were empty below 60.
3. Everything was then rerun on the training cells to keep per-segment features (`bank2_*`, `base2_*`). The rule
   and the A bins above were chosen, and the free α nuisance was added.

All of this happened before the freeze and used training cells only. The first-version files `base_*.npz` and
`bank_*.jsonl` remain in the work folder; nothing was deleted.
