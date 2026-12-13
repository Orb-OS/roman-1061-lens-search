# Literature search: persistent homology and wavelet scattering for strong-lens finding

Date run: 2026-12-11. Searcher: independent Claude subagent (Opus 5.5). I did not read `v3/PIXEL_SIGNATURES.md` before or during this search.
Scope: arXiv and NASA ADS, 2015-2026, plus general web search. I did not log in, use an API key or contact anyone.

## Verdicts

| Technique | Verdict |
|---|---|
| 1. Persistent homology / TDA (superlevel-set H0/H1 persistence) for arc or ring detection | **Adjacent use only.** No paper found that applies persistent homology or TDA to finding strong lenses, arcs or Einstein rings, or to strong-lens modelling or substructure. TDA is well established for weak-lensing maps, the cosmic web and the CMB. It has also been used for image-level source detection (DRUID) and for ring-shaped black-hole images. |
| 2. Wavelet scattering transform for lens finding, including on polar-unwrapped images | **Adjacent use only, with one close methodological precursor.** No paper found that applies the Mallat / Cheng-Ménard scattering transform to strong-lens finding, modelling or substructure. The scattering transform is well established for weak-lensing convergence maps, the ISM, LSS and radio-galaxy morphology. However, **Hartley et al. 2017 (arXiv:1705.08949)** found lenses by applying a Gabor filter bank to *polar-transformed* stamps, then classifying statistical moments of the filter responses with an SVM. That is in effect a first-order, single-layer wavelet-modulus feature on polar-unwrapped images. Any novelty claim for "scattering on polar-unwrapped stamps" must cite it and limit the claim to the multi-layer scattering cascade (second-order coefficients), not to "wavelet features on polar images". |

**Suggested honest wording:** "To our knowledge (arXiv metadata and web search, Dec 2026; ADS full text not reachable), neither persistent homology nor the wavelet scattering transform has been used for strong-lens finding. Both are established for weak-lensing statistics. A polar-transform Gabor filter bank with an SVM was used by Hartley et al. (2017)."

## Query log

arXiv = arxiv.org/search, searchtype=all. This searches metadata (title, authors, abstract, comments, etc.), not full text. Hit counts are as the page reported them. All queries were run on 2026-12-11.

| # | Engine | Exact query | Hits | Relevant outcome |
|---|---|---|---|---|
| 1 | Web search | `persistent homology strong gravitational lens detection arcs` | n/a | None on strong lensing; surfaced 2007.13724 (weak lensing), 2202.00698 (black-hole images), Meng et al. 2026 ApJS (see note) |
| 2 | Web search | `wavelet scattering transform strong lens classification` | n/a | None on lensing; surfaced 2403.03016 (radio galaxies) |
| 3 | Web search | `topological data analysis strong lensing arXiv` | n/a | Weak lensing only (2007.13724, 2506.13439) |
| 4 | Web search | `scattering transform gravitational lensing substructure dark matter subhalos` | n/a | Weak lensing only (2103.09247); no substructure use |
| 5 | Web search | `"Detection of Strong Gravitational Lenses with Lens-Topology Relation and Arc-Assisted Annotations"` | n/a | Checked: "topology" here means a DETR attention module, not TDA (see note) |
| 6 | arXiv | `persistent homology lens` | 29 | 0 gravitational-lensing papers ("lens" figurative or lens spaces) |
| 7 | arXiv | `scattering transform lens` | 39 | 0 Mallat-scattering papers on lensing |
| 8 | arXiv | `"persistent homology" lensing` | 5 | All weak lensing or cosmic web; 0 strong lensing |
| 9 | arXiv | `"scattering transform" lensing` | 21 | All weak or CMB lensing, or other; 0 strong lensing |
| 10 | arXiv | `"topological data analysis" lensing` | 3 | Weak lensing (2) plus 1 biomedical paper |
| 11 | arXiv | `"strong lens" topological` | 0 | none |
| 12 | arXiv | `"wavelet scattering" galaxy` | 16 | LSS, 21-cm, radio-galaxy and weak-lensing uses; 0 strong lensing |
| 13 | arXiv | `"scattering transform" galaxy morphology` | 2 | 2403.03016, 2409.07528 |
| 14 | arXiv | `"persistent homology" galaxy` | 18 | Cosmic web, voids, BAO, DRUID; 0 strong lensing |
| 15 | arXiv | `"gravitational lens" "persistent homology"` | 0 | none |
| 16 | SciX/ADS (built-in browser; ui.adsabs.harvard.edu now 301-redirects to scixplorer.org) | `full:"persistent homology" full:"strong lens"` | not returned | Page stuck on "This search is taking longer than expected" for more than 30 s |
| 17 | SciX/ADS | `abs:"persistent homology" abs:"lens"` (astrophysics database) | not returned | Same failure |
| 18 | arXiv | `"scattering transform" "strong lensing"` | 0 | none |
| 19 | arXiv | `"scattering transform" "strong lens"` | 0 | none |
| 20 | arXiv | `"persistent homology" "strong lensing"` | 0 | none |
| 21 | arXiv | `topological "lens finding"` | 0 | none |
| 22 | arXiv | `Betti "gravitational lens"` | 0 | none |
| 23 | arXiv | `"Einstein ring" topological` | 4 | None use TDA (caustic topology or wormhole rings) |
| 24 | arXiv | `"scattering transform" "interstellar medium"` | 7 | ISM and dust uses (listed below) |
| 25 | arXiv | `"persistent homology" "cosmic microwave background"` | 1 | 1712.08159 |
| 26 | Web search (extended) | `"persistent homology" "strong lensing" OR "gravitational arcs" OR "Einstein ring" detection` | n/a | None; surfaced HLA-Net 2611.05438 (skeleton-based, not TDA) |
| 27 | Web search (extended) | `"scattering transform" OR "scattering network" "strong gravitational lens" finding classification` | n/a | None; surfaced the Gabor-SVM lens finder 1705.08949 |
| 28 | Web search | `topological data analysis dark matter substructure strong lensing images persistence` | n/a | None on strong-lens substructure |
| 29 | Web search | `scattering transform polar coordinates log-polar image classification rotation invariant galaxy` | n/a | No scattering plus polar galaxy paper; 2104.11244 (rotation-equivariant WST, per search snippet) |
| 30 | SciX/ADS | `full:"scattering transform" full:"strong lens"` (astrophysics database) | not returned | Same failure as rows 16 and 17 |
| 31 | arXiv | `"scattering transform" subhalo` | 0 | none |
| 32 | arXiv | `"persistent homology" subhalo` | 1 | 2204.00443 (halo point clouds, not lensing) |
| 33 | arXiv | `"scattering transform" "Einstein ring"` | 0 | none |
| 34 | arXiv | `"persistent homology" astronomical images` | 2 | 2410.22508 (DRUID), 2404.08245 (PixHomology) |
| 35 | arXiv | `"topological data analysis" galaxy morphology` | 0 | none |
| 36 | arXiv | `"persistent homology" "weak lensing"` | 4 | Listed below |
| 37 | Web search | `"persistent homology" lensed quasar OR "lens candidates" OR "lens search" machine learning features` | n/a | None |

Verification fetches: I opened the arXiv abstract pages of 1705.08949, 2611.05438, 2202.00698 and 1802.03609, and the ar5iv full text of 1705.08949 to confirm the polar transform. The other IDs come from arXiv search-result listings (ID, title and abstract as shown there).

## Relevant papers found

### Strong-lens finding: closest precursors (neither is TDA nor a scattering transform)
- **arXiv:1705.08949**, Hartley, Flamary, Jackson, Tagore & Metcalf (2017), "Support Vector Machine classification of strong gravitational lenses". The authors apply a polar transform to each stamp, convolve it with a Gabor filter bank, and feed the mean, variance, skew, kurtosis and local energy of the responses to an SVM. Confirmed in the ar5iv full text. **This is the key precursor for "wavelet features on polar-unwrapped stamps".**
- **arXiv:1802.03609**, Metcalf, Meneghetti et al. (2018/2019), "The Strong Gravitational Lens Finding Challenge". The challenge included SVM and arc- or ring-finder entries alongside CNNs.
- **arXiv:2611.05438**, "HLA-Net: A Physics-Guided Skeleton-Based Framework for Automatic Gravitational Arc Detection" (2026). Arc detection by skeletonisation, geometric verification and circle fitting. The abstract uses no TDA or scattering terms; I read only the abstract.
- **arXiv:0712.3063**, "A method to search for strong galaxy-galaxy lenses in optical imaging surveys" (2008). Thresholding plus arc shape moments. Conceptually close to superlevel-set components, but it uses no persistence.
- **arXiv:1305.3608**, "Multi-color detection of gravitational arcs" (2013). A classical arcfinder with colour selection.
- **Meng, Wu, He, Jiang & Zhang (2026, ApJS 284)**, "Detection of Strong Gravitational Lenses with Lens-Topology Relation and Arc-Assisted Annotations". In this paper "topology" is a DETR-style module that biases attention using box relations; it is not persistent homology. I found it via web search and the dataset page (DOI 10.12149/101752). I did not retrieve its arXiv ID or bibcode.

### TDA / persistent homology: adjacent uses
- Weak lensing:
  - 2007.13724: Heydenreich et al. 2020, persistent Betti numbers of aperture-mass maps for cosmic shear.
  - 2301.12890: Euclid Prep. XXVIII 2023, forecasts for 10 higher-order weak-lensing statistics, including persistent homology.
  - 2506.13439: Prat et al. 2025, DES Y3 wCDM from spherical persistent homology of convergence maps.
  - 2605.07720: Biagetti et al. 2026, TopoFisher learned topological summaries, weak lensing as the main application.
- Cosmic web and LSS:
  - 1811.08450: Xu et al. 2018, voids and filament loops.
  - 2009.04819: Biagetti et al. 2020, primordial non-Gaussianity.
  - 2006.02905: Kono et al. 2020, BAO.
  - 2011.12851: "Persistent homology of the cosmic web I" (found via web search).
  - 2409.01905: Aggarwal et al. 2024, SDSS voids.
  - 2512.07236: Li et al. 2025, Betti curves.
  - 2604.16853 and 2604.09148: Yu et al. and Rossi 2026, neutrino mass.
  - 2604.02300: Wang et al. 2026, neutrino mass.
- CMB: 1712.08159, Cole et al. 2017, persistence diagrams and CMB non-Gaussianity.
- Reionisation: 1812.00462, Elbers et al. 2018; 2111.11910, Thélie et al. 2021.
- Haloes and subhaloes, not lensing: 2204.00443, Cisewski-Kehe et al. 2022, persistent homology distinguishes CDM from WDM subhalo distributions.
- Image-level astronomy:
  - **2410.22508**: Shaw et al. 2024, DRUID, source detection and deblending in astronomical images with persistent homology. This is the closest image-level analogue to H0 superlevel-set components.
  - 2404.08245: Ceccaroni et al. 2024, PixHomology, 0-dim persistent homology on 2-D astronomical images.
  - **2202.00698**: Christian et al. 2022, TDA of black-hole images, counting H0/H1 features of ring-like images. This is the closest analogue to using H1 to detect a ring, but it is not about galaxy-scale lensing.
- ISM: 2501.05581, Taghribi et al. 2025, cavities in a simulated galaxy's ISM.

### Scattering transform: adjacent uses
- Weak lensing:
  - 2006.08561: Cheng et al. 2020, introduces the scattering transform for cosmology.
  - 2103.09247: Cheng & Ménard 2021, dark energy and neutrino mass.
  - 2404.16085: Cheng et al. 2024, HSC Y1 constraints.
  - 2310.17557 and 2405.10881: Gatti et al., DES Y3.
  - 2403.03807: Grandón et al. 2024, baryonic feedback.
  - 2510.09761: Marinichenko et al. 2025, FLAMINGO baryons.
  - 2506.05090: Craigie et al. 2025, neural-field scattering transform.
  - 2610.29937: Chen et al. 2026.
  - 2510.13968: Boone et al. 2025, CMB and weak lensing.
- CMB and sphere: 2609.25548, Abghari et al. 2026, HAWCS scattering transform on spherical maps.
- LSS and 21-cm:
  - 2108.07821, 2204.13717, 2310.16116: Valogiannis et al.
  - 2310.15250: Régaldo-Saint Blancard et al. 2023, SimBIG.
  - 2204.02544: Greig et al. 2022.
  - 2505.14400 and 2605.27087: Jiang et al.
- Galaxy morphology:
  - 2403.03016: Tolley 2024, wavelet scattering networks for Fanaroff-Riley radio-galaxy classification.
  - 2409.07528: Euclid Prep. LXVII 2024, a scattering-based network that generates galaxy morphologies for shear calibration.
- ISM and dust:
  - 1905.01372: Allys et al. 2019, RWST.
  - 2007.08242: Régaldo-Saint Blancard et al. 2020.
  - 2010.11963: Saydjari et al. 2020, classification of MHD simulations.
  - 2212.06182: Lei et al. 2022, HI morphology.
  - 2507.05217: Liu et al. 2025, optical cirrus morphology.
  - 2305.14419: Auclair et al. 2023, wavelet phase harmonics.
- Instrument: 2308.02028, Velicheti et al. 2023, Roman WFI dark images with the wavelet scattering transform.
- Rotation-equivariant scattering: 2104.11244, Saydjari & Finkbeiner 2021, wavelets defined on polar angle and log radius in Fourier space. I saw this only in a web-search snippet and did not open its abstract page.

### Strong-lens modelling or substructure using TDA or scattering
None found (rows 4, 28, 31 and 32).

## Limits of this search
1. **ADS / SciX full-text search was not reachable.** ui.adsabs.harvard.edu now redirects to scixplorer.org. In the built-in browser the search API call stayed pending for more than 30 s on three queries (rows 16, 17 and 30), and WebFetch returned an empty JS shell. I used no API key, as instructed. **No ADS hit counts and no full-text search results exist in this record.**
2. arXiv search covers metadata (title, abstract, comments), not full text. A paper that uses persistent homology or scattering features only inside its methods section, without naming them in the abstract, would be missed.
3. Web search returns summarised top-10 results; it is not exhaustive. Conference workshop papers (for example NeurIPS ML4PS) and theses not on arXiv may be missed.
4. Synonyms not tried: "Morse theory", "Euler characteristic" for lens images, "Minkowski functionals" for lens finding, "wavelet phase harmonics" for strong lensing, "kymatio" with "lens".
5. Very recent preprints may not be indexed by the web-search engine yet.
6. Recommended follow-up before any public novelty claim: rerun rows 16, 17 and 30 on ADS full text, plus `full:"Betti" full:"strong lens"` and `full:"scattering" full:"lens finding"`, when the service responds.

## ADS full-text retry (lead, 11 Dec 2026, built-in browser, no login)

`ui.adsabs.harvard.edu` redirects to scixplorer.org (SciX). The results page is served, but the search backend often hangs ("This search is taking longer than expected").

| # | Query (SciX/ADS syntax) | Result |
|---|---|---|
| 1 | `full:"persistent homology" full:"strong lens"`, sorted by date | **12 hits.** I read page 1 (10 titles); page 2 hung. |
| 2 | `full:"persistent homology" AND (full:"strong lensing" OR full:"Einstein ring" OR full:"lensed arc" OR full:"lens finding")` | Hung for over 50 s; no result. |
| 3 | `full:"persistent homology" full:"strong lensing"` | Hung for over 50 s; no result. |

The 10 page-1 titles from query 1 are listed below. All are weak-lensing, cosmology, mission-overview or review papers in which both phrases appear somewhere in the full text:
- Giblin+ 2026, KiDS-1000 clipped shear
- Jalali Kanafi & Movahed 2026, morphology and SBI
- LSST DESC 2026, AI/ML opportunities
- Euclid Collaboration 2025, Overview
- Castiblanco+ 2024, weak-lensing PDF
- Rouhiainen 2024
- Aluri+ 2023, two records
- Perivolaropoulos & Skara 2022
- Snowmass 2022

None of these titles is a strong-lens-finding method paper. I judged them by title only and did not read the texts. Two hits on page 2 are unread.

**Status:** the full-text check is PARTIAL. Two hits are unread, queries 2 and 3 did not complete, and the scattering-transform queries were not reached. Retry before Monday. If it is still incomplete, the pack says so.

## Monday wording (decided by Ops, 11 Dec 2026)

- **S4:** "To our knowledge, persistent homology has not previously been applied to strong-lens finding (search log attached; ADS full text not yet searched)." If the ADS retry completes, change the parenthesis to match the result.
- **S7:** framed as an extension of Hartley et al. 2017 (arXiv:1705.08949) to a multi-layer scattering cascade, with that paper cited prominently.
