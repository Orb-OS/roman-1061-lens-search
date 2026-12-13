# B2 results: detection-free population inference (PROTOTYPE)

Instructed by Ops for Josh, 12 Dec 2026. The rules are in `frontier/PREDECLARATION_B1_B2.md` (sha256 `e901a36c…8374` at the freeze, the `dd531bed` version;
amendments B2-A1/A2 were appended afterwards and change no test, split, rate or bar). The design is in `DESIGN.md`. Nothing here is a discovery claim, and the novelty of the method is
UNVERIFIED (no literature check has been done).

## Outcome: MEASURED NEGATIVE (T1 and T2 failed)

| Test | Predeclared bar | Measured (held-out evaluation mocks) | Verdict |
|---|---|---|---|
| T1 coverage | 68% interval covers true N in 60–76% of r > 0 mocks | 14/200 = **7.0%** (Wilson 95%: 4.2–11.4%) | FAIL |
| T1 bias | median (N̂ − N)/σ within ±0.5 | **+2.63** | FAIL |
| T2 null | at r = 0, 95% interval excludes 0 in ≤ 10% of mocks | 30/50 = **60%** (46–72%); median N̂ = 143 hosts | FAIL |
| T3 power | at r = 2%, 95% interval excludes 0 in ≥ 50% of mocks | 39/50 = 78% (65–87%) | Nominal PASS, but not real power (see below) |
| T3 (report only) | power at 0.5% / 1% | 33/50 = 66% / 35/50 = 70% | — |
| T4 θE (report only) | 68% coverage of mean θE, r ≥ 2% | 39/100 = **39%** (30–49%) | — |

- **What the mocks are.** There are 50 evaluation mocks per rate, 250 in all. Each is a bootstrap of the M = 1,379
  pooled held-out hosts.
- **Injections.** True N is 7, 14, 28 and 69 at the four rates; that is 5,900 fresh injections, none failed.
- **Freeze order.** The estimator was frozen at 2026-12-12T20:01:03Z (`FREEZE.json`) before any held-out cell was
  loaded. Every held-out mock was scored once.
- **T3 is not evidence of power.** The null mocks already exclude zero 60% of the time, with N̂ ≈ 143. The r > 0
  mocks inherit the same bias: median N̂ is 145, 165, 167 and 207 against true values of 7, 14, 28 and 69 (207 is the cap of the N grid, 0.15·M;
  28 of 50 mocks at 5%, and 59 of 250 overall, sit at the cap, and 245 of 250 have their 95% upper bound there). So the
  nominal T3 pass measures the null bias, not sensitivity to lenses. The outcome rule needs T1, T2 and T3 all
  passing, so the result is MEASURED NEGATIVE whatever T3 shows.

## Why it fails (descriptive, measured after the tests; nothing was re-tuned)

The fraction of null hosts with a host-centred tangential segment (the frozen rule) is:

| Cells | A > 0 | of which R < 1.5″ |
|---|---|---|
| Training: 60y62 / 61y61 / 62y57 | 12.6% / 9.1% / 25.4% | 6.2% / 4.1% / 16.8% |
| Held-out: 61y65 / 62y63 / 63y57 / 63y64 | 17.0% / 17.7% / 14.5% / 17.8% | 9.9% / 11.3% / 7.9% / 10.2% |

- Training hosts are dominated by 61y61, which has the lowest null rate. The held-out cells run higher.
- The excess sits at small arc radius (R < 1.5″), where injected arcs also land: lensed bank hosts reach 34–49%
  A > 0, at a median R of 1.0–1.4″ for θE ≤ 1.2″.
- The free null-level nuisance α cannot separate a higher null rate at small radius from lenses. The excess is read
  as about 10% of hosts being lensed.
- The training leave-one-cell-out check had already shown this: with 62y57 held out, the null exclusion rate was
  40%.

**Root cause.** In this field, a residual-segment statistic varies between cells by more than the whole lens signal
of a 2–5% rate. Most injected arcs (56% of held-out injections) leave no host-centred segment, and bright arcs
(F146 21.5–22.5) are missed almost as often (50%) as faint ones, so the per-host statistic, not source brightness,
is the main limit. Detection-free inference would need one
of the following, each a design change for a new predeclaration and not attempted here:
- a statistic whose null calibrates inside each field (for example a control channel with no lens response);
- many more training cells, so the cell-to-cell null spread can be modelled;
- a far stronger per-host statistic (for example v2 ΔBIC); its compute cost was not affordable here.

## Real field (UNVERIFIED prototype output; read with the failed tests)

The frozen estimator was applied after T1–T3 had run (`real_field.json`):

| Field | Hosts | N̂ | 68% interval | 95% upper |
|---|---|---|---|---|
| 7 cells, pool | 2,920 | 352 | 197–438* | 438* |
| 4 held-out cells, pool | 1,379 | 165 | 99–207* | 207* |

\* The 68% and 95% upper ends are at the edge of the estimator's grid (0.15·M), so they are truncated; neither is a
real interval end or upper limit.

These numbers are **not** a lens count. They repeat the null bias measured in T2: held-out null mocks with no lenses
give N̂ ≈ 143. Real rates are expected near 1e-3 per massive galaxy, at most about 3 lenses in 2,920 hosts. This prototype
gives **no usable estimate or upper limit** on the real lens population of these cells. Per-cell values are in
`real_field.json`. The training cells there are in-sample for q0 and q1.

## Pre-freeze changes (training cells only; stated for the record)

1. **Statistic v1** (strongest geometry-passing segment, A bins at 15 and 60) gave N̂ = 0 at 5% in a training smoke
   test. It was replaced by the curvature-centred rule and new A bins after rerunning the training cells with
   per-segment features.
2. **Freeze v1** (`FREEZE_v1_superseded.json`, kept) applied its own fallback, "largest S_SYS if none qualifies",
   and chose S_SYS = 1.0. Its own leave-one-cell-out table showed that this was the worst value (null exclusion 39%,
   coverage 20%).
   - The fallback was amended to "the closest to the targets", which gave S_SYS = 0.5 (freeze v2, `FREEZE.json`).
   - The amendment was made before any held-out cell was loaded.
   - No S_SYS value met the training targets. The best had null exclusion 13% and coverage 53%. So failure on the
     held-out cells was foreseeable from training alone.

The predeclaration itself (tests, splits, rates, bars) was not changed.

## Limits and UNVERIFIED items

- 7 cells only. The pools hold 1,541 training hosts and 1,379 held-out hosts. Cell 62y57 contributes only 232 hosts
  and has the highest null rate.
- Injections inherit the simulation realism limits of v2 and v3: SIE plus shear, a parametric source, one measured
  arc SED (L003345) with an UNVERIFIED tilt spread, and the partner-cell PSF. Injection behaviour is not real-lens
  behaviour.
- The statistic uses the F106/F146/F158 stack only; colour is not used.
- Mocks are bootstrap resamples of a single held-out pool, so mocks at the same rate share hosts and are correlated.
  The Wilson intervals treat them as independent and are therefore optimistic.
- The known-lens list's VizieR part is UNVERIFIED (its query failed when the list was built). The real-field result
  with known-lens hosts included is essentially the same (`*_incl_known`).
- Real-like recall in the v3 sense does not apply to B2 (there is no per-host detection), so it is not reported.
