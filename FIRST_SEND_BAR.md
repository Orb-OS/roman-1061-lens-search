# First-send bar, amended (11 Dec 2026), instructed by Ops

**Written and committed BEFORE 62y57_208's empirical-PSF physical-test result is seen.**
- At the time of writing, that run has been started (porting agent, review_records/phys_emp). It has not reported.
- The lead has not seen any part of its output.
- If it lands before this commit, the commit message and this record will say so.

## Why the bar is amended
- The original bar (Ops, 11 Dec) was: catalogue-clean AND physical tests AND centre-robust v2 AND blind grader. It was predeclared.
- Its "physical tests" gate fails the known ECLIPSE lens L003345 under both a Gaussian and an empirical PSF:
  - counter-image observed S/N −18.9 at the predicted position (Gaussian −10.4), because the host model absorbs it;
  - curvature ridge centre 1.34–1.45″ from the host;
  - the empirical PSF widens σ from 0.34″ to 1.02″, so FAIL becomes UNINFORMATIVE.
- A gate that rejects a confirmed real lens is not valid. Ops ruled to demote it.
- The failure is recorded as a finding in versions.jsonl.

## Amended bar
A candidate qualifies for first send only if ALL of these hold:
1. **Catalogue-clean.** No match in ECLIPSE (all grades), SIMBAD 10″, the DES and Legacy lens lists that cover the field, or NED 30″ objects typed as lenses. VizieR must be queried, or its unavailability recorded.
2. **Physics checks:**
   - **(a) v2.2 graded counter-image.** Median counter-image LLR ≥ 5 across the 5-jitter ensemble (rule Rg, D7), at ≥ 8 of 9 offsets. **This threshold is fixed now and will not move.**
   - **(b) Rival gate** (v3/ports/rival.py): lens beats BOTH the two-blob blend and the ring model, with the same ΔBIC margin rival.py uses as its PASS, at ≥ 8 of 9 offsets.
3. **Centre-robust v2.2.** Confirmed at ≥ 8 of 9 offsets (D7).
4. **Blind grading.** Six or more independent graders, with planted lenses, simulations and nulls in the batch. The grader panel must recover the planted lenses at a stated rate, and the candidate must score above every null in the batch.

## The old physical tests
The colour, lens-model and curvature tests (review_records/phys, phys_emp) become **recorded ensemble features**. They are no longer a gate.

## Validation required before (2a) and (2b) count
1. Both must PASS L003345. They must also PASS L013749 once its own-cell (61y64) PSF is built.
2. Their false-pass rates must be measured and stated, separately for injected two-galaxy blends, injected rings, and nulls (held-out non-lens hosts). Each rate needs n and a 95% CI.
3. Until both are done, no candidate qualifies, whatever else it passes.

## Monday send rule (Ops, 11 Dec 2026, instructed by Ops). This supersedes the physics bar as the send gate.

**Bar validation at n=91** (review_records/bar_validation):
- the frozen physics bar falsely passes 4/30 nulls (13%, CP 95% 4–31%), 1/30 blends and 2/31 rings;
- the rival gate adds nothing beyond the counter-image check.

The bar stays frozen. Its measured false-pass rate is stated plainly; the n=100 figures go here when the run completes.

**Bar validation, final (n = 100 per class; completed 12 Dec 2026 03:02 UTC; review_records/bar_validation/final_n100.json).** These figures supersede the n=91 interim. Rates are given with Clopper-Pearson 95% CIs.

| Class | (2a) counter-image | (2b) rival gate | Both (the bar) |
|---|---|---|---|
| Nulls (held-out non-lens hosts) | 12/100 | 62/100 | **12/100 (12%, 6.4–20.0%)** |
| Injected two-galaxy blends | 14/100 | 46/100 | **14/100 (14%, 7.9–22.4%)** |
| Injected rings | 5/100 | 54/100 | **4/100 (4%, 1.1–9.9%)** |

- **Known-lens control L003345:** (2a) passes at 8/9 offsets, (2b) at 9/9, both together at 8/9. This meets the ≥ 8 of 9 bar.
- **L013749** (own-cell 61y64 PSF, wide err cutout; review_records/bar_validation/data/known_L013749.jsonl): (2a) passes at 8/9 offsets (offset 0,+0.6 is not gated), (2b) at 9/9, both together at 8/9. This meets the ≥ 8 of 9 bar. Both known lenses therefore pass.
- **Reading the table:** the rival gate removes almost nothing beyond the counter-image check, only 1 ring. On its own it passes about half of every class.
- **What it means for candidates:** the frozen physics bar falsely passes about 1 in 8 non-lenses and about 1 in 7 blends. A candidate passing it is **not** evidence of a lens by itself, and the Monday pack must state this rate next to any bar result.

**To be sent, a candidate needs:**
1. a calibrated ensemble P(lens) on held-out data, with a stated false-positive rate; and
2. richer-card blind grading, with planted lenses, simulations and nulls in the batch.

**If nothing clears this by Sunday night,** the pack goes out as method, signatures, reproducibility and the ranked list, with **no discovery claim**.

**The 4 physics-passing nulls** (61y59_76, 61y59_168, 61y61_141, 63y58_76):
- they go into the next blind batch, unlabelled, mixed with planted lenses and clean nulls;
- they also get ensemble features and a colour check;
- any of them that looks like a real lens becomes a candidate on its own merits. That does not rescue the bar.

## Grading role (Ops, 11 Dec 2026, after the blind4_mixed result; instructed by Ops)

**Blind grading is a veto.**
- A grader consensus of X removes a candidate.
- Positive grading (P or above) is required only for candidates with θE ≥ 0.9″.
- Below 0.9″ the claim rests on the calibrated ensemble.

**Why:** blind4_mixed gave 0/84 false positives, but recall was 0/18 for θE < 0.9″ and 16/24 for θE ≥ 0.97″.

**Weight-bearing batches use Opus graders only.**
- Recall on the 7 planted lenses: Opus 3, 3 and 4 of 7; Sonnet 2, 2 and 2 of 7.
- All three Sonnets graded the 0.97″ planted double as X.
- Sonnet grades add noise without adding recall.

## Veto hardening (Ops, 11 Dec 2026, after blind4_rich2; instructed by Ops)

**Why:** blind4_rich2 (review_records/blind4_mixed/RICH2_RESULTS.md) graded the known lens L013749 X on all six graders. Its rich card was 19-25% saturated, so under the plain veto rule a real lens would have been removed.

1. **Threshold.** The veto fires only when at least 4 of 6 Opus graders give X **on the existing card styles** (blind3g and 5band). Rich-card grades never count towards a veto.
2. **Saturation check.** Any card with more than 5% saturated (clipped) pixels in any panel is flagged unreliable, and a veto from that card does not count. The fraction is computed by the renderer and recorded in the key.
3. **Rich-card fix before reuse.** Before rich cards are used again, every panel gets a per-panel asinh stretch normalised to the host galaxy's peak, so a bright host cannot saturate its panels. The fixed renderer must pass check 2 on all cards, L013749 included, before grading.

Until (3) is done, rich cards are an extra view only for θE < 0.9″ candidates, where no veto applies.

## Monday deliverable approved by Josh (relayed by Ops, 12 Dec 2026 about 00:30 UTC; instructed by Ops)
- A **top-20 ranked list "for expert inspection"**, explicitly **not a discovery claim**: each galaxy with its measured confidence (calibrated P(lens) where in domain, and its rank) and the method's limits stated (held-out FPR with CI, recall by stratum, edge coverage, PSF-domain exclusions).
- No conclusions are drawn before Monday.
