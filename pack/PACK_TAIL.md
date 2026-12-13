
## What did not work (measured negatives)

These are results, kept in deliberately. Each had its principal tests predeclared (amendments are documented) and was run once on its test data.

| Method | What it tried | Outcome | Source |
|---|---|---|---|
| v3 calibrated ensemble | v2.2 features plus a rival-model check and pixel-level arc signatures, calibrated to a lens score on training injections | Held-out false-pass 3 of 200 null records, 196 distinct hosts (1.5%, 95% CI 0.31% to 4.32%): 3 of 120 prior-selected, 0 of 80 drawn from all hosts; real-like injection recall 0 of 16 (training evaluation partition, the only one with injections); 0 of 7 catalogued candidates, 0 of 5 for grades A and B; does not beat v1 | v3/PREDECLARATION_v3.md R1 to R6 |
| Physics bar | Counter-image and rival-model checks as a send gate | Falsely passes non-lenses at n = 100 per class: nulls 12% (6.4% to 20.0%), blends 14% (7.9% to 22.4%), rings 4% (1.1% to 9.9%) | FIRST_SEND_BAR.md |
| B1 residual mining | Flag hosts whose leftover pixels the model cannot explain | False-flag rate held (6 of 1383, 0.43%), but bright-arc recall 0 of 249 and L011565 ranked 16 of 67 | frontier/B1/RESULTS.md |
| B2 population inference | Count lenses from field-wide statistics without detecting any | 68% coverage 7.0% against a 60% to 76% target; at a true rate of zero, 60% of mocks excluded zero | frontier/B2/RESULTS.md |

**How the checks did on the catalogued control L003345:**

| Check | Result for L003345 |
|---|---|
| The original physical tests (colour, lens-model counter-image, curvature) | Failed: only colour passed. These tests were demoted to recorded features. |
| The amended physics checks (graded counter-image plus rival model) | Passed at 8 of 9 offsets. So did L013749. |
| v2.2 detection at T = 5000 | 0 of 9 offsets. T was set on 120 training non-lens records, 118 distinct hosts: 3 exceed it and 2 meet the detection rule. |
| v2.2 confirmation rule | 8 of 9 offsets. |

No candidate meets the first-send bar.

## CNN cross-check

Two CNN cross-check columns (pretrained and fine-tuned), the choice between them post hoc on 7 catalogued lens candidates and not validated.
- **Coverage.** The CNN field holds 104 of the 112 empirical objects; all 8 missing objects are in cell x60y59. It holds 8 fallback rows, matched by position to objects scored under a neighbouring skycell's ID.
- **Training overlap.** Matched by sky position across overlapping skycells, 71 of those 104 were in at least one model's training data: 65 as pretraining hosts and 57 as hard negatives in the fine-tuned model's contaminant class. 14 of the fallback top 20 were also hard negatives. Rows are marked in the tables.
- **Top 20.** No empirical top-20 object reaches p_lens 0.5 under either model.
- **Agreement with v2.2.** CNN scores do not track the v2.2 statistic:
  - Spearman +0.054 (A) and −0.098 (B) over the 100 objects with both scores;
  - −0.166 (A, n = 38) and −0.083 (B, n = 33) over hosts each model never saw.
- **The CNN neither supports nor removes any entry.** The list stands as ranked for expert inspection.

Further detail:
- **Simulated validation, pretrained against fine-tuned:** area under the curve 0.977 against 0.972; recall at a 1% false-positive rate 0.81 against 0.76. The validation set also picked the pretraining epoch, so these figures are optimistic.
- **The fine-tune and the catalogued candidates.** It moved 3 of the 7 into its contaminant class:
  - L011570: 0.69 became 0.009;
  - L011565: 0.97 became 0.20;
  - L007887: 0.45 became 0.15.
- **Hypothesis (UNVERIFIED):** the contaminant class partly learned "real cutout against simulated cutout" rather than "not a lens". Its training contaminants were real hosts from this field, many of them in our lists.

## Limits

1. **No discovery claim.** Nothing here is a confirmed or claimed lens. The top 20 is for expert inspection.
2. **The v2.2 statistic ranks; it does not detect.** See the control table above.
3. **v3 is a measured negative.**
   - Its 3 of 200 false-pass rate was measured on null records drawn at random (196 distinct hosts). It does not tell us how many of the 53 v1-flagged hosts it scored would pass by chance, because those hosts were preselected.
   - Five of the 7 catalogued candidates were scored from cutouts with a borrowed PSF.
4. **The physics bar falsely passes non-lenses** (see above). A pass is not evidence of a lens by itself.
5. **Small θE.** Sensitivity is poor below about 1″ (see "How to read"). The blind-grading runs that show this are small: 3 objects below 0.9″, with 6 graders each.
6. **PSF and scoring route.**
   - 533 of the 651 records (525 objects) were scored with a Gaussian fallback PSF. They are indicative only.
   - v3 did not score them, which is not the same as rejecting them.
   - 12 empirical records (5 in the top 20, including #1) used the cached-PSF cutout route. Its equivalence to the full coadd is UNVERIFIED.
7. **Fit stability.**
   - Some hosts' five fits disagree widely in statistic and θE (see the range columns).
   - On a recompute on a second machine, 11 of 196 hosts changed the sign of their single-start statistic; 8 of 196 changed the stage-1 gate. Spearman agreement was 0.859 for the statistic and 0.894 for θE.
   - The ranking therefore uses the five-fit median where it exists.
8. **Coverage and edges.**
   - All 651 flag IDs are accounted for; 641 records have a numerical score.
   - L009995 is at a cell edge and L004229 is in a catalogue gap.
   - 6 of the 18 supplement cells are v2's own training or held-out cells.
   - 054m53x58y60_35 carries a wrong "empirical PSF" label; its PSF is Gaussian.
9. **Catalogue cross-match.** Only SIMBAD lens types and ECLIPSE were checked for every row. NED and the DES and Legacy tables cover the 11 Dec flags only; VizieR is UNVERIFIED. Novelty is not established.
10. **B2 failed calibration.** Its field estimate is the null bias, not a lens count and not a limit.
11. **B1 failed recall.**
    - Its null sample excluded catalogued lenses but not our v1 flags. 47 of its 2,961 eligible null hosts are v1 flags in the merged view (17 calibration, 30 held-out). The raw count is 48 of 3,119; the one extra is the control L003345, which B1 excluded as a known lens.
    - Excluding the 17 calibration flags would move B1's threshold from 7910.83 to 7912.01. The frozen outcome stands.
12. **CNN.** Cross-check only, with the post hoc choice and the training overlap above.
13. **Injections are analytic or simulated.** Real-lens recall rests on the 7 scorable catalogued candidates (5 of grade A or B), so its intervals are wide.
14. **Commissioning data.** The PSF and its wings varied during commissioning. Most hosts had no empirical PSF.

## Future exploration: ideas, not results

These came from questions raised on 11 Dec. None is a result. No novelty is claimed, because a literature check has not been done.

- **Already tried here: residual mining (B1) and population inference (B2), both measured negative.** Each failed for a reason we can name. The forward model absorbs bright arcs; the null rate drifts between cells. So each has a concrete next version rather than a dead end.
- **Pixel-level arc signatures.**
  - Structure-tensor ridges (S2) and persistent homology (S4) are already v3 features.
  - Source-plane multi-segment collapse (S5) was tested in development and held out. It is conditional: it barely correlates with v2 but is weak on injections.
  - The wavelet scattering classifier (S7) failed its leakage retest and is out of every claim.
- **Real against simulated.** Test whether a CNN's contaminant class tracks realness rather than lens-ness. Score real non-lens hosts and real lenses against simulated lenses placed on real hosts, with training hosts held apart.
- **Telescopes cross-examining each other.** Predict what an object should look like in Euclid, Roman, Rubin and JWST. Treat disagreements as a discovery signal.
- **Arc texture and dark-matter substructure at survey scale.**
- **Symbolic regression of mass profiles** across many lenses (speculative).
- **The method itself.** Predeclared tests, adversarial review, measured negatives and full version logging, as an auditable protocol for AI-assisted searches.

## Method and reproducibility

See METHOD.md. The code, predeclarations, results and review records are in experiments/roman-fullfield-lens-search on branch claude/roman-lens-search-r3 of the Orb-OS/orb-skills repository.
- The candidate tables are generated by pack/build_tables.py from the inputs listed with full SHA-256 hashes in pack/INPUTS.json. The v3 field run is included as v3/results/field_v3_final.jsonl.
- The pixel data are the public MAST L3 coadds listed in inventory/1061-skycell-products.json.
- The pack is sent from one fixed commit, the pushed head of that branch, named in the covering note.

## Appendix: provenance and audit

- **Origin.** This work was done by AI agents (Claude, with Codex reviewers) for Orb, instructed through Orb's operations lead. Every result in this pack had an independent adversarial review. The reviews are recorded next to each result and under review_records/.
- **CNN runs.** The CNNs were trained and run on an Apple M2 Max in an audited job runner, under a pinned and reviewed job script (270370ed).
  - Two review findings on that script remain open: a guard-test gap, plus stage times being lost if training raises.
  - A later fix exists but is unreviewed and was not used.
- **The CNN join and statistics.** These were independently reproduced.
  - Round 1 of the pack review found that the first v2.2 correlations included four placeholder scores. The figures above are the corrected ones.
- **Large intermediate outputs.** These are held outside git with SHA256SUMS files, for example the cross-machine recompute.
