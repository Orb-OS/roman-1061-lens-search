# B1 design note: discovery from what the model can't explain

Prototype B1 under `frontier/PREDECLARATION_B1_B2.md` (dd531bed, sha256 e901a36c…8374). Instructed by Ops for Josh.
This is a prototype, not a result, and nothing here is a discovery claim. The code is `b1core.py`, `b1split.py` and
`run_b1.py`. Every constant is in `b1core.PARAMS` and is fixed before T1. The freeze record holds the sha256 of the
parameters and of each code file.

## Data and noise

- **Per cell.**
  - Five L3 coadds (F062, F106, F146, F158, F213) and the inverse-variance F106/F146/F158 detection stack, from
    `cell.Cell` via `v2core.CellContext`.
  - The cell's empirical per-band PSF (41 × 41 px stacked stars) and noise calibration, read from the existing
    v2work context cache.
- **Noise.** σ_b = s_b · err_b, where s_b is the cell's measured scale between the err map and the sky scatter. Each
  band's background is the clipped median of the patch, subtracted.
- **Patch.** A 512 × 512 px core tile on a fixed grid from pixel 0. The fit domain is the core plus a 64 px margin.

## Forward model (every detected source)

1. **Detection.** On the stack, smoothed with σ = 1 px, take S/N > 3 and at least 5 px per segment.
   - Deblend on local maxima with S/N ≥ 6 (5 × 5 window). A secondary peak is kept if it is ≥ 15% of the segment's
     top peak and ≥ 4 px from a kept peak.
   - Each source's size is its Voronoi share of its segment. The stamp half-size is clip(3 r + 8, 12, 80) px.
2. **Profiles.**
   - Bright sources (detection peak S/N ≥ 30): a bulge (Sérsic, free n) plus an exponential disc, sharing a centre.
   - All other sources: one Sérsic.
   - Centre ±2.5 px, n 0.3–6, q 0.15–1, r_e 0.3–60 px (disc 0.5–120 px). The core is oversampled ×5.
   - Profiles are convolved with the band PSF by FFT.
3. **Shape fit.** The shape is fitted on the stack and shared by all bands.
   - Each component has a per-band linear amplitude ≥ 0, so colour gradients between bulge and disc are allowed.
   - Pixel variance is σ² + (0.03 · data)².
4. **Robustness.** For sources with peak S/N ≥ 15: fit, then clip positive outliers (smoothed residual S/N > 3, more
   than 0.25″ from the source centre, dilated 2 px), then refit. Clipped light stays in the residual: light the model
   can't explain is not absorbed into a host profile.
5. **Gauss–Seidel order.** Brightest source first.
   - Pass 1: other segments are masked.
   - Pass 2: neighbours' models are subtracted, and sources with peak S/N ≥ 15 are refitted once, reusing the pass-1
     clip map.
   - A final sweep refits every per-band amplitude.
6. **Reach.** Only sources whose stamp reaches a scored host's 0–3.3″ disc are fitted, plus sources whose stamps
   overlap those. Sources out of reach cannot change any host score. This is a cost saving only.

## Residual score (fixed in code before T1)

- **Residual background.** Subtract the large-scale residual background from each band: a 48 px mesh (2.6″)
  of block medians, 3 × 3 median-filtered and interpolated bilinearly. Smooth residual structure is the main null
  confusion; v3's pixel signatures band-passed for the same reason.
- **Per band.** z_b = G₁(resid_b) / (sm_ratio_b · √(σ_b² + (0.10 · model_b)²)). The 0.10 model-error floor is used in
  the score only; the fit keeps 0.03.
  - G₁ is a σ = 1 px Gaussian.
  - sm_ratio_b is the cell's measured ratio of smoothed to pixel sky scatter. It carries the correlated noise.
- **Coherent excess.** Zc = Σ_b z_b / √5.
- **Unexplained structure.** Connected pixels with Zc > 3 and z_b > 1 in at least 3 of the 5 bands (coherent across
  bands).
- **Host score.** For each segment, take the pixels in the 0.3–3.0″ annulus around the host centre. If there are at
  least 6, the segment scores ΣZc / √npix.
  - The host score is the maximum over segments, or 0 if no segment qualifies.
  - The core (r < 0.3″) is excluded.

## Hosts

- **Host list.** `cell.select_hosts`, the v1 host list for the cell: is_extended, F146 kron AB 15–22. The catalogue
  centroid is the host centre.
- **Edge hosts.** A host is an edge host if less than 90% of its 0–3″ disc is valid in all bands. Edge hosts are kept
  out of the null counts and are reported.
- **Lens exclusion.** A patch is excluded from the nulls if a catalogued lens is within 10″ of its core. Catalogued
  lenses are `inventory/known-lenses.json`: ECLIPSE (all grades) plus SIMBAD lens types. The VizieR part is
  unreachable and UNVERIFIED.

## Seeded split (`b1split.py`)

- **Cells.** These are fixed by the predeclaration.
  - Calibration: 60y62, 61y61, 62y57.
  - Held-out: 61y65, 62y63, 63y57, 63y64.
- **Patches.** Every patch is used.
- **Injection plan.** Seed 20261212.
  - Hosts come from the injector's own host selection (`inject_v2.matched_hosts`) in held-out cells, outside the
    excluded patches.
  - The simulation set is 250 injections: 50 at each θE in 0.5, 0.8, 1.2, 1.8 and 2.5″.
  - The real-like set is 100 injections with the v3 real-like θE draw (log-normal, median 0.85″, truncated at
    0.3–2.5″). It is reported separately.
  - Rendering is `inject_v3.injection_for_host`: SIE plus shear, an exponential source plus clumps, the L003345 SED
    with a tilt, F146 21.5–25, and the PSF inject_v2 assigns: a partner-cell PSF only for 63y64 (60y62's), otherwise the host cell's own PSF
    (264 of 350 injections; review-B1 F7).
  - Hosts in one patch run are unique and at least 15″ apart. The stack injection is the inverse-variance
    combination of F106, F146 and F158, as v2 does it.
- **Arc S/N.** This is the S/N that defines the bright subset. It is the matched-filter S/N of the noiseless
  injected arc:
  - S/N² = Σ_b Σ_pix inj_b² / (f_b (s_b err_b)²), over the 12″ injection stamp.
  - f_b is the cell's correlated-noise factor.

## Tests (predeclared bars, unchanged)

- **Freeze.** T = the 99th percentile of calibration host scores (numpy linear interpolation), over non-edge hosts in
  non-excluded patches. A host is flagged if its score is above T.
- **T1.** The flag rate on held-out non-edge hosts in non-excluded patches. Pass: the rate is ≤ 2% and its Wilson
  95% upper bound is ≤ 4%.
- **T2.** Recall at T for the simulation set.
  - Pass: recall ≥ 50% for arc S/N ≥ 20, with a Wilson interval.
  - All injections, each θE bin and the real-like set are reported without a bar.
- **T3.** L011565 (054m53x59y62_46) is scored from its NPZ among the 67 non-empty cutouts in `mac1_cutouts/review`,
  the same cutout cohort.
  - Pass: rank in the top 5%, that is rank ≤ 3 of 67.
  - These cutouts are 167 px and have no err arrays. Every cohort member is treated the same way:
    - σ is the robust scatter of pixels more than 3.5″ from the centre;
    - the PSF is a Gaussian at the cell's recorded FWHM;
    - sm_ratio is 0.58, the v2 default.
  - The 439 px ECLIPSE cutout with err arrays is scored as a cross-check only.
- **T4 (report only).** v2.2 ΔBIC (`v2core.process` score, one fit) is run on the same T2 injections and on a seeded
  sample of held-out null hosts. The v2 threshold is set to B1's measured held-out flag rate. Overlap of hits is
  reported.

## Design iterations before the calibration run

These were made on one calibration patch (060y62 tile 4,4) before any calibration scoring. The held-out cells were
untouched.
- **Speed.** Stamps capped at 80 px, Voronoi source sizes, short refits, and only sources in reach of a host. This
  took the patch from 238 s to 55 s.
- **Score.** The model-error floor went from 0.03 to 0.10, and the 48 px residual background was added. Both
  reduced the scores of halo and core misfits on the smoke patch's 4 hosts.
- **Exploratory injection.** 3 injections into that calibration patch: one host, θE 1.2″, F146 22, 23 and 24. Under the final score settings they
  scored 387, 131 and 386, against that host's null score of 144. This was noted, and the design was not changed
  after it.

## Known weaknesses (stated before the run)

- Spiral arms, tidal features, satellite or spike streaks and big discs are "unexplained structure" too. They set
  the null threshold.
- A detected arc gets its own Sérsic, which explains part of it. The curvature left in the residual is what B1 sees.
