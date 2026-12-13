# 054m53x58y56_21: own-cell PSF refit, predeclaration (13 Dec 2026), instructed by Ops

Written and committed **before** any star stamp is read or any refit is run.

**Why this host, and the selection effect.** 058y56_21 was picked because it already ranks high: v2.2 PSF-fallback rank 4 of 476, and B1 cohort rank 2 of 67. It is the only fallback top-20 host that ranks high on both. Picking one host for its high score is a selection effect. Whatever the refit shows, it says nothing about the other 475 fallback flags, and it is not a discovery claim. Ops approved the refit on 13 Dec.

**What is done.** This follows the L013749 route:
1. Choose about 30 point-like stars in cell 054m53x58y56 with `v2/psf_cell_stars.py list` (F146 18–22, nearest neighbour > 2″, off the image edges).
2. Ranged-read their 167 px stamps from the public Roman L3 coadd. No whole coadds are fetched.
3. Build the own-cell PSF with `psf_cell_stars.py build`. It needs at least 8 stars per band; with fewer, the run stops and reports "PSF not buildable", which is not a result.
4. Ranged-read a wide cutout of the host with its err arrays, so the noise model is the coadd's own and not the defaults.
5. Run the frozen v2.2 cascade (v2core as committed; gate T_GATE = 0) and, if gated, the D7 5-jitter ensemble on this one host.
6. Optional, report only: score the host with the frozen v3 model. The caveat stands: this is a ranged-read cutout, not a full coadd, so it is outside v3's calibration domain.

Nothing in the r2 ranked list, the predeclared v2.2/v3/B1/B2 results or any frozen threshold changes.

**Before values** (r2, Gaussian fallback PSF at the cell's recorded FWHM, default noise):
- gated: yes;
- D7 ensemble median ΔBIC 7281 (stage-1 7693);
- θE 1.193″;
- counter-image LLR 0 (NOT_TESTABLE colour);
- tangential PASS.

**Outcome rule**, fixed now, applied to the D7 ensemble median with the own-cell PSF and real noise:
- **HOLDS UP:** gated, and median ΔBIC ≥ 5000 (the D8-frozen detection threshold, which the r2 value exceeded), and |θE − 1.193″| ≤ max(0.15″, half the range of θE across the 5 jitters).
- **WEAKENED:** gated, with median ΔBIC between 0 and 5000, or with the θE shift beyond that tolerance.
- **DROPS:** not gated, or median ΔBIC ≤ 0.

Reported alongside, with no bar:
- counter-image LLR, colour, tangential and curvature results;
- the own-cell PSF FWHM per band against the recorded FWHM the fallback used;
- where the new median would sit against the 53 empirical-PSF flags (report only: the list is not re-ranked);
- the frozen v3 score with its caveat.

**Reporting.** An independent review checks the result before it enters the Monday pack. It then goes in as one dated addendum row with before and after values, the outcome word above and the selection-effect sentence. The r2 list is not edited.
