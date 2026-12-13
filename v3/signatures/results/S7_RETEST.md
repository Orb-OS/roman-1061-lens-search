# S7 host-leakage retest and S2/S4/S7 stacks

Lead brief (instructed by Ops), 11-12 Dec 2026, with the independent review of d962b390 (`v3/PIXEL_SIGNATURES_REVIEW.md`) folded in: M1 (null source and leakage judgement), M2 (host-clustered CIs) and M3 (development overlap). Windows laptop only, one process, BLAS threads 1. Code: `v3/signatures/s7_retest.py` (stages `cells`, `eval`, `eval2`) and `v3/signatures/disjoint_eval.py`.

**Until S7 passes the rule below, S7 stays out of every claim.**

## 1. Design and pass rule (stated before the `eval2` run)

This section was written before `s7_retest.py --stage eval2` was run and before any morphology-matched number was seen. The first-draft design (null pool including development nulls, a pass rule on the leak column, a plain bootstrap) is superseded by M1 and M2. Its `eval` stage output is a featurisation cache only and is not reported.

### What changes in S7

- **S7** is the frozen classifier `results/s7_lda_frozen.json`: same keys, means, scales and weights; nothing refitted.
- **S7r** is the same frozen classifier reading the galaxy-subtracted residual only. The one change is in `sigs.Prep`:
  - Prep normally divides the band-passed residual by σ = sqrt((s·err)² + (0.03·host)²), which carries the host's light profile.
  - S7r replaces σ with a constant inside the valid mask.
  - DoG, masks, annulus normalisation, polar unwrap and filters are unchanged.

### Morphology

- One single-Sérsic fit (n, ellipticity 1−q, r_e, PA; centre fixed at the v2 stage-1 centre) to each stamp's stack host-model image.
- Least squares on log intensity, R ≤ 2.5″, six starts.
- The same procedure is used for injection hosts and nulls.

### Nulls (M1)

- **Pool:** galaxies in the held-out cells 61y59, 61y61, 62y57 and 63y58 that are neither set-B injection hosts nor development nulls.
  - The pool is the held-out rerun's fresh matched nulls (`m_null`) minus the development overlap, plus up to 30 further unused hosts per cell from v2's matched-host pool (`m_null2`, stamped by `--stage cells`; every label already in the development or held-out stamp sets is excluded).
  - The development nulls and all 40 `v2_null_m` are excluded.
- **Matching:**
  - Standardised (F146 kron mag, core colour, log Sérsic n, ellipticity).
  - For each disjoint set-B host, its K = 5 nearest pool galaxies are taken; the matched null set is their union.
  - Balance is reported per variable (medians, KS p).
- **Limitation, stated in advance:** this pool is still drawn from v2's magnitude- and colour-matched host population, the same population the injection hosts came from. A host-only AUC against it therefore sits near 0.5 largely by construction. That is why it is not the deciding test below.

### Development overlap (M3)

- **Development nulls:** any (cell, label) that appears as `null_matched`, `null_all` or `null_extra` in `S/sigwork/features.jsonl`.
- **Disjoint subset:**
  - set-B injections, uninjected hosts and artefact injections, keeping only hosts that were not development nulls;
  - nulls that were not development nulls.
- **Every number below is on the disjoint subset.** Set A's 40 hosts are all development nulls, so set A is scored against disjoint nulls only and is flagged.

### Confidence intervals (M2)

- 2000 host-cluster bootstrap resamples. A cluster is one host galaxy, carrying all its injections and its own null record if it has one.
- Positives and nulls are both resampled.
- The same method covers AUCs, paired values, differences and stacks.

### Pass rule (applied separately to S7 and to S7r)

S7 passes only if all of P1 to P4 hold.

| # | test | criterion | what it tests |
|---|---|---|---|
| P1 | host-only AUC: uninjected disjoint set-B hosts against the morphology-matched nulls | cluster CI contains 0.5 | no morphology-driven host leak (weak by construction; see above) |
| P2 | Δ = AUC(set B against morphology-matched nulls) − AUC(set B against its own uninjected hosts) | cluster CI contains 0 | **decisive**: does scoring against nulls flatter the AUC compared with scoring against the injection's own host? |
| P3 | low-S/N paired P(art_lowsn > own host) | ≤ 0.55 (count and binomial p reported; low power, 16 hosts before the M3 cut) | no response to flux at the noise floor beyond chance |
| P4 | zero-flux paired | = 0.50 | determinism only: the stamp is bit-identical to the host (M4) |

The signal itself (set B against own hosts, and the paired value) is reported with cluster CIs, but it is not part of the leakage rule.

### Stacks

- **Score:** the sum over members of ECDF_ref(feature). ECDF_ref is the 120 held-out-rerun matched nulls, a fixed monotone transform. No weights and nothing fitted.
- **Stacks:**
  - S2+S4;
  - S2+S4+S7;
  - S2+S4+S7r;
  - with v2 (set A only, because set-B injections have no v2 run): v2+S2+S4 and v2+S2+S4+S7;
  - v2 alone.
- **Scored against** the disjoint nulls (those with v2 for v2 stacks). Each stack is also given as a difference from its best single member, with a cluster CI.
- **Real-lens null fractions:** the fraction of the disjoint nulls scoring ≥ the lens.
  - L003345 and L012487 sit in 63y64, a training cell of the S7 LDA, so their S7-containing ranks are not held out.
  - L013749 uses the wide err cutout and its own-cell PSF.

## 2. Results

Run 11-12 Dec 2026, Windows laptop, one process, BLAS threads 1. Outputs: `results/s7_retest_summary.json`, `results/s7_retest_eval2.txt`. The first-draft `eval` stage printed an analysis before `eval2` ran; that analysis used the superseded design (development nulls in the pool, and a NaN colour that collapsed the matched set to 5 nulls) and is not reported. `eval2` drops 3 pool galaxies with a non-finite colour or fit.

### Samples (disjoint subset, M3)

- Set B: 132 injections on 33 hosts (7 hosts that were development nulls dropped). Artefact sets: 50 pairs each on 13 hosts.
- Null pool: 161 galaxies (66 fresh `m_null` that were not development nulls, 95 `m_null2` stamped for this retest; 62y57 had only 6 unused pool galaxies left, the other cells 36-119). Thin but adequate: K = 5 per host gives 103 distinct morphology-matched nulls.
- Balance, hosts against matched nulls (medians; KS p): F146 20.12 / 20.31 (0.53); colour 1.38 / 1.36 (0.59); log n 0.32 / 0.48 (0.29); ellipticity 0.39 / 0.29 (0.20).

### Pass rule outcome (host-cluster 95% CIs, 2000 resamples)

| feature | P1 host-only vs matched nulls | P2 Δ (vs matched nulls − vs own hosts) | P3 low-S/N paired | P4 zero-flux paired | verdict |
|---|---|---|---|---|---|
| **S7 (frozen)** | 0.594 [0.491, 0.702] ✓ | +0.073 [−0.040, +0.176] ✓ | **0.560** [0.420, 0.673] (28/50, p = 0.48) ✗ | 0.500 ✓ | **FAIL (P3)** |
| **S7r (residual-only input)** | 0.579 [0.474, 0.680] ✓ | +0.066 [−0.058, +0.178] ✓ | **0.580** [0.480, 0.686] (29/50, p = 0.32) ✗ | 0.500 ✓ | **FAIL (P3)** |
| S2 (reference) | 0.507 [0.398, 0.616] ✓ | +0.006 [−0.099, +0.115] ✓ | 0.400 [0.286, 0.520] (20/50) ✓ | 0.500 ✓ | PASS |
| S4 (reference) | 0.469 [0.360, 0.586] ✓ | −0.031 [−0.131, +0.073] ✓ | 0.500 [0.353, 0.647] (25/50) ✓ | 0.500 ✓ | PASS |

**S7 fails the pre-stated rule and stays out of every claim.** Read the failure precisely:
- It fails only P3, by a margin that is not significant (28/50, p = 0.48). The test is underpowered: it cannot show that S7 responds to sub-noise flux, and it cannot clear it either. Under the rule as written, not clearing it means FAIL.
- P2's point estimate is the largest of the four (+0.073; S2 +0.006, S4 −0.031): scoring S7 against matched nulls rather than the injection's own host flatters it by about 0.07, although the CI includes 0. P1 points the same way (0.594, lower bound 0.491).
- Removing the host-profile term from the input (S7r) costs 0.111 [0.057, 0.168] of AUC against matched nulls, and S7r against its own hosts is 0.557 [0.496, 0.626]. So a substantial part of the frozen S7's score is read from the σ map, which carries the host's light profile (review L5). S7r does not remove the P1/P2/P3 tendencies, so the σ term is not their only source.

### Signal without any null set (injected against own host)

| feature | set B vs own 33 hosts (unpaired) | paired P(injected > own host) |
|---|---|---|
| S7 | 0.661 [0.581, 0.746] | 0.750 [0.644, 0.848] (99/132) |
| S7r | 0.557 [0.496, 0.626] | 0.682 [0.576, 0.780] (90/132) |
| S2 | 0.668 [0.596, 0.748] | 0.742 [0.636, 0.833] (98/132) |
| S4 | 0.661 [0.590, 0.731] | 0.621 [0.508, 0.735] (82/132) |

Against their own hosts S7, S2 and S4 are tied (S7 − S2 −0.007 [−0.053, +0.043]; S7 − S4 −0.000 [−0.085, +0.083]; `heldout_disjoint.json`).

### Stacks (ECDF sum; disjoint nulls n = 68, all with v2; host-cluster CIs)

| stack | set B (132 inj) | set B vs morphology-matched (103) | set A (200 inj; hosts are development nulls) |
|---|---|---|---|
| S2+S4 | 0.692 [0.595, 0.781] | 0.676 [0.587, 0.761] | 0.699 [0.612, 0.785] |
| S2+S4+S7 | 0.733 [0.637, 0.816] | 0.724 [0.639, 0.801] | 0.714 [0.633, 0.796] |
| S2+S4+S7r | 0.690 [0.590, 0.781] | 0.681 [0.596, 0.762] | 0.672 [0.585, 0.758] |
| v2+S2+S4 | n/a (no v2 on set B) | n/a | 0.699 [0.614, 0.780] |
| v2+S2+S4+S7 | n/a | n/a | 0.708 [0.622, 0.794] |
| v2+S2+S4+S7r | n/a | n/a | 0.677 [0.589, 0.759] |
| v2 alone | n/a | n/a | 0.585 [0.497, 0.673] |

Differences (same resamples):
- B: (S2+S4+S7) − S7 = +0.004 [−0.068, +0.076]; (S2+S4+S7) − (S2+S4) = +0.040 [−0.001, +0.082]; (S2+S4+S7r) − (S2+S4) = −0.003 [−0.053, +0.045].
- A: (v2+S2+S4) − (S2+S4) = −0.000 [−0.046, +0.046]; (v2+S2+S4+S7) − (v2+S2+S4) = +0.010 [−0.025, +0.043].
- No stack is distinguishable from its best member. v2's raw ΔBIC adds nothing to S2+S4.

### Real-lens null fractions (fraction of the 68 disjoint nulls scoring ≥ the lens; resolution 1/68)

| lens | S2+S4 | S2+S4+S7 | S2+S4+S7r | v2+S2+S4 | v2+S2+S4+S7 | v2 alone |
|---|---|---|---|---|---|---|
| L013749, wide err cutout + own-cell PSF | 0.06 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 |
| L003345 (63y64: S7 not held out) | 0.15 | 0.09 | 0.06 | 0.15 | 0.07 | 0.43 |
| L012487, ECLIPSE position (63y64: S7 not held out) | 0.13 | 0.10 | 0.07 | 0.34 | 0.21 | 0.78 |
| L012487, catalogue host (63y64: S7 not held out) | 0.18 | 0.10 | 0.06 | 0.41 | 0.29 | 0.96 |

Single features: S2 0.03 / 0.21 / 0.38 / 0.44; S4 0.22 / 0.28 / 0.01 / 0.04; S7 0.00 / 0.06 / 0.13 / 0.06; S7r 0.07 / 0.15 / 0.24 / 0.01 (same lens order).

## 3. Consequences

1. S7 (and S7r) FAIL the pre-stated rule on P3. S7 stays out of every claim. The stacks containing S7 are reported for completeness only.
2. S2 and S4 PASS all four criteria, and their held-out signal survives the cleanest comparison (injected against own host).
3. To clear or condemn S7 on P3 would need a powered low-S/N test (several hundred pairs on many hosts, with noise added to the injection), and the cascade ablation from review M5. Neither is run here.

