# Roman programme 1061 lens search

A full-field search for galaxy-scale strong gravitational lenses in the public Level-3 coadds of NASA Roman Space Telescope programme 1061 (the commissioning field of the galaxy cluster Abell 3128). It produced 20 flagged targets for specialist analysis and validation. **It makes no discovery claim.**

The write-up is `pack/report/report.pdf`. `METHOD.md` describes every stage; `CANDIDATES.md` lists the candidates; the `PREDECLARATION*.md` files record each stage's tests before its test data were touched.

Contact: Joshua Boyd, Orb · josh@orb-events.co.uk. Licence: MIT (see `LICENSE`).

## Reproducing

- **Data.** The public MAST L3 coadds listed in `inventory/1061-skycell-products.json`, fetched one file at a time with byte counts and SHA-256 receipts by `fetch.py`.
- **Environment.** Python 3.12 with numpy, scipy, astropy, asdf and roman_datamodels; the CNN stage used torch 2.15.0. See the compute table below.
- **Stages.** v1 flagging: `run_field.py`, `search.py`, `lenscore.py`, cuts from `calibration/`. v2.2 scoring: `v2/`. v3 ensemble and pixel signatures: `v3/`. Residual mining and population inference: `frontier/`. CNN cross-check: `cnn_crosscheck/` and the code in `mac/` described below.
- **Tables.** `python -I pack/build_tables.py <this folder>` rebuilds `pack/TABLES.md` from the hash-pinned inputs in `pack/INPUTS.json` and stops on any mismatch. It runs as published in this copy.
- **Report.** `pack/report/build_report.py` rebuilds the report from `pack/report/report.md`; the figures come from `make_stamps.py` and `make_annotated.py`, which read stored cutouts that are not included here (they are derived from the public coadds by `batch_cutouts.py`).

### What has been shown to reproduce

- **Tables: reproducible from this copy.** `pack/build_tables.py` runs as published and rebuilds `pack/TABLES.md` from its hash-pinned inputs.
- **One lens-model score: replayed exactly.** On the Windows laptop, this copy's v2.2 code (as committed here) rescored empirical #1 (`054m53x63y58_66`) at stage 1 from its stored cutout and its skycell's cached PSF and noise context. It reproduced the recorded statistic (7859.885088350438) and θE (0.2801116628415789) exactly. Those four input files are derived data, not included here; they are available on request.
- **End to end: not demonstrated.** The full search has not been rerun from this copy. It needs the 229.9 GB of public coadds and the cutouts derived from them.
- **Lens model module.** `review_records/phys/lensmodel.py` (singular isothermal ellipsoid deflection, Keeton 2001 form; sha256 `15d91eb3a9c1ec243dbe73ecdf6ec81da03c3ec8683115a3af700826e49a9e22`, not edited) is included because `v2/v2core.py` imports it.
- **Import check.** Of the 111 Python files, 103 import cleanly in a fresh interpreter. The other 8:
  - `v2/score_maxuse_v22.py` needs `mac/maxuse_v2.py`, part of a withheld job runner (it also handles request pacing and file deletion), so it cannot run from this copy;
  - `mac/cnn_render.py` imports `lenscore` from the folder root, so run it with the root on the Python path;
  - `frontier/B1/b1x4.py` takes the folder root as its first argument;
  - `frontier/B2/explore_features.py`, `frontier/B2/inspect_training.py`, `frontier/B2/smoke_timing.py` and `v2/addenda/r2_supplement/hashcheck.py` read local paths when imported (set the `<WORKDIR>` and `<HOME>` placeholders first);
  - `pack/assemble.py` reads its arguments when imported.

## Compute environment

| | Windows laptop | Apple M2 Max Mac |
|---|---|---|
| Operating system | Windows, x86-64 (version not recorded) | macOS 26.6.2 |
| Processor and GPU | not recorded | Apple M2 Max, 12 CPU cores, 30-core GPU (PyTorch MPS) |
| Memory | not recorded | 32 GB |
| Python and packages | Python 3.12; numpy, scipy, astropy, asdf, roman_datamodels (versions not recorded) | CPython 3.12; staged numpy 2.4.5, scipy 1.18.1, astropy 8.0.3, asdf 6.0.0, roman_datamodels 1.2.0, torch 2.15.0 |
| Stages | v1 flagging (also on the Apple M2 Max Mac for 4 batches), v3, B1, CNN rendering, tables and report | CNN training and scoring; single-start v2.2 scoring of a 198-host selection |

The pipeline runs on both machines. Results are close but not bit-identical: v1 flags and cutouts matched exactly; the same v2.2 code on the same 196 hosts agreed at Spearman 0.859 (statistic) and 0.894 (θE), with 11 of 196 single-start statistics changing sign. The report's Appendix F explains this and its effect on the 20 targets.

## CNN code

Included: `mac/cnn_render.py` (the renderer), `mac/cnn_simset.py` (the simulation set builder) and `mac/cnn_train_core_excerpt.py`, a verbatim excerpt of the model, training and scoring code. The job runner that embeds that code (`mac/roman_cnn_train_job.sh`, sha256 `805ec3300169957da11f74958ff0c75dc1ef8c47dd8239151af103e854694da5`) is withheld because it interleaves it with host-specific sandbox and network guards; the excerpt's header gives the exact line ranges copied and omitted. The excerpt is for reading and checking, not a standalone script.

## Withheld, available on request

| Path | Files | What it is |
|---|---|---|
| `mac/` | 46 | the job runner (input pinning, environment isolation, network and process guards), its tests, its review records and run notes. The CNN science code from this folder is included (see below). |
| `review_records/` | 144 | internal review and test records. Several hold scientific test outputs referred to in METHOD.md (blind grading, the physical send-bar tests, edge coverage, cross-matches). One module from it, `review_records/phys/lensmodel.py`, is included because `v2/v2core.py` imports it. |
| `MONDAY_PACK_PLAN.md` | 1 | internal planning or costing note |
| `PROGRAMME.md` | 1 | internal planning or costing note |
| `frontier/B1/REVIEW_B1.md` | 1 | review record |
| `frontier/B1/REVIEW_T4.md` | 1 | review record |
| `frontier/B1/chain_after_freeze.ps1` | 1 | local orchestration script |
| `frontier/B2/REVIEW_B2.md` | 1 | review record |
| `pack/MONDAY_PACK_DRAFT.md` | 1 | internal planning or costing note |
| `roman_lens_job.py` | 1 | job runner entry point or its tests |
| `test_guards.py` | 1 | job runner entry point or its tests |
| `v2/addenda/58y56_21/REVIEW.md` | 1 | review record |
| `v2/addenda/r2_supplement/REVIEW_CLAUDE.md` | 1 | review record |
| `v2/addenda/r2_supplement/REVIEW_CODEX.md` | 1 | review record |
| `v3/CNN_COSTING.md` | 1 | internal planning or costing note |
| `v3/PIXEL_SIGNATURES_REVIEW.md` | 1 | review record |

## Provenance

- This copy was made from Orb's internal repository (not public), commit `c57105fadd9305b07ddac57df96f543f8206359f`. In that repository the results are fixed at commit `90df1e8bbf277af7d1241fc3556209db1fe22823` and the first version of the report at `24cf5ae24c3e7718445dcd8c29e7d142fc28940b`. These hashes are internal provenance; this public repository is the place to reproduce from.
- Provenance lines inside the files ("instructed by Ops", "the lead", dates) are left as written: they record when and on whose instruction each test was fixed. Machine names are generalised to "Windows laptop" and "Apple M2 Max Mac".
- **Redaction.** Local file paths were replaced with placeholders (`<WORKDIR>`, `<HOME>`, `<ARCHIVE>`, `/Users/<user>/`, `<ARCHIVE>:`); `<DRIVE>` stands for a local drive root used only by free-space checks, so set it to your own before running those scripts. Machine names were generalised as above. Nothing else was edited. Where a redacted file's SHA-256 was pinned in another file, the pin was updated to the public hash. Every file that differs from the internal commit is listed below; every other file is byte-identical to it. `mac/cnn_train_core_excerpt.py` is new (sha256 `3b8448c53a515090091cc148b3545fe8ea4ec8a0c9a2ffb30083a5e77798e2ae`).

| File | Original sha256 | Public sha256 |
|---|---|---|
| `CANDIDATES.md` | `a01f31d58ebfca398dc0ae5cac770f3ba29d61a4c70676529efdb6f07fe998b0` | `bd1475d5780b8f5a0c3458a043382189d3dbe66e3cfec09d1e629aaec56e30ec` |
| `KEY_TO_CAND_ID_MAP.json` | `5db9b98a02d6e7839093c40fcc53040a680fd9d65df79f050aa52c693564980b` | `47c49dc1a9e516e75d2489cc390f2a14d5f7576a0f3c7655c059d046c28d1c76` |
| `batch_cutouts.py` | `4326c2011ae8cf6e883e81d494f67c657f3c0d99bcd659f119ac1984c69d2b0d` | `f322ec723907df3395e4e7a30bf36834581f12ef224e4bf3e1dae9c39580d6c2` |
| `cnn_crosscheck/cnn_crosscheck.json` | `8564fb5c6da35c9d514d27ddfdc2aaf872bbef1a94c6a4650082f824d2076e1d` | `c7228f44502d2322dad1eda9d2c29713d3b7abec3ab908a909df1d6216d5773d` |
| `fetch.py` | `f9c823ce43c8165fe7e55fd5c71335b5ad45e33c87b0749f410b8aff55280469` | `1fc2dc77c8b26f241734210c9f90c715a6cfc60cf090e7c76e31af994d974809` |
| `frontier/B1/CROSSCHECK_RANKED.md` | `0a479b3468f75437a1fc7db27ebb754c79c2e5a13cb4c6e5a7a5aa262dc5aef0` | `bbf5807e157633ff1b157213d88a5d9c43ae54823f962ce9b0023a2e8b0eec48` |
| `frontier/B1/RESULTS.md` | `e2109a4924b6772f8e6c5172be38ed9b15287f742e78800c29310e8cd1806055` | `74966e66c38b14872ec2ad544977c97c35cf3416c134bb468c2c627d941a9446` |
| `frontier/B1/b1diag.py` | `0bf58c4cfe9c1ec47cc85c924a7b7e95be92628116c7eea4477f5c53d23226d7` | `a43dd4c26a68185d70dd43360610c1f4ffb1de150efc939f7b75471812f6f5d7` |
| `frontier/B1/b1eval.py` | `650da1bcaf1cfd3521a1e3910649791c98850de267cd0030d0e9e29e7f327b4f` | `8c0fb43971e566855c8d9a810b019a2467c84f34f0d602387e9729d1f335c964` |
| `frontier/B1/b1x4.py` | `fbfdb43982684ba46fe12b5f50fc4e1cf3f124fcc616bd001033c803f7de281b` | `5b8f4dbb574dd305e9948f67613a6c8935abe4659195c57ad96b55ba55fc3378` |
| `frontier/B1/run_b1.py` | `930cc97e079b1bb78cbe7bd47457b8913e691a0aa6e0998cb23c63f68c805bb4` | `3e41bd3e926905e6fd54c5966977dc5f36af7d673749ba1b77bf5e3094c101f9` |
| `frontier/B2/FREEZE.json` | `c36dd23d54fdc4a59f2c2351787f3955b5871ebc645ee6a6c2b850fcccd7883e` | `cff016542590f1bcc43225c27914abfedf82052fef4a156d0d34cad77e122f7f` |
| `frontier/B2/FREEZE_v1_superseded.json` | `9503b94192a11a28bae68e6bb0b26f5147b4c561de12771e0422db3c38f19653` | `258419c0597081ec8b1f8b2754076ac942c1e4f27c7b653009334718d506f9d8` |
| `frontier/B2/b2core.py` | `6b7ad9f5bda1afb4bdacb57f7f42220847e19c6fbe501040a9bd0ae147c21f7e` | `223081c80c1e15cae8a37835ae5890cf35e92190a01f0b308f322c05b56f94e6` |
| `frontier/PREDECLARATION_B1_B2.md` | `ac36f2eb6ce33ca4f2437a868b5204ebd29cc666b7088205defe7ecfef0f2da7` | `c3f7c52c7ba8c840dd224560a03cf4b373c58ce2cc879066cde2c5235b65a6fe` |
| `mac/cnn_render.py` | `df1b153e2dfc04e0768daab6936757774e3e1c6fc519d5d127935c3b6c870650` | `56c59a84de3aa959f39633209e6d2b221d7ba969d7e9cbe9301755790a1db03d` |
| `mac/cnn_simset.py` | `613c9cca149d1e36ab0e57f743e59549644a00208f7e53437267a9718aa458f3` | `cea98bea4e3d4840db00715d4ad97169f7a85739c341ef6235ce380be6496222` |
| `pack/INPUTS.json` | `5a91cd51241e22c504cf5df131cc163e79a8fb7a370adad40524271cf3085963` | `a4efb6e9a860db9f8c578e8fd43c8136ebd9acef080a71e7782c87640ce5d92d` |
| `pack/TABLES.md` | `c0f723ceae0f7da9aea67898de16cb73154fcaec21200566038fdbcc253a4af3` | `65c8ffa9358b262dad53cebfd78ecc1ae5c58f0371e0e0bd36009d791140a8f0` |
| `pack/build_tables.py` | `302118f1b7b31cff0becb80501537ec491bd4e82192894628b8ee2bd4f08574c` | `7086fe1aa1f91c14a8ea8d308f34d4a0382697388989089e83cbf8b558d662d1` |
| `pack/report/build_report.py` | `05a04f89ff05926511fb4fd1d6e872c36facd6562575b03d7848895466327f78` | `014d0e9e97f00810ad1fc5ff08cb7492a1419f9fc3195fecc828d28710a3ad5d` |
| `pack/report/img/ANNOT.json` | `5cf7d99248bc2cf2c2ac0f3af44452f119f6c61fa94576f241d67ff8814ebc52` | `c7c47f866b217c7cda26746f1d18f7c563d6949423c2df33eb2e2640b3a758ef` |
| `pack/report/img/STAMPS.json` | `5471a19a39d62d1c392598d226d10dfa6ef0aa437f17aa398a92583dcff03e3a` | `924e9c37b85f415dc97ae2b2388da2938143d5d0c87760124a3bdc6aa848230d` |
| `pack/report/report.md` | `9dcd22ca23cc1eae0b2cc6f0ac7ad475ada30ddb3021d5629ee4f9e402def871` | `b650cb806e77854e84e260ce70fa7c019d79eb7ec9db507d6469c2fc0d932cd4` |
| `v1_2/compare.py` | `0e51b365fbf9700b141e0252d90911ba82055b4a3ec36cf58fa0c7b273ddb856` | `66232f64318f305adc2c4f64456bb2b848c8c4feba9ae0b04d35833459ef44d0` |
| `v2/PREDECLARATION_v2.md` | `416f11fcb74b47cffd87427492161f1c7bdfb38742f320bab96e49007f512589` | `9a46037e6ff2be4f024619f71272413b73312fbb90530f86290082a3095a6147` |
| `v2/addenda/58y56_21/RESULTS.md` | `f793297df020cc82fb0d17803a89944bcecce611ebd9d61247b186a22ff5d01e` | `c13d4c1689d3d91164129713dc6f0c57d9df547b85ada619945ed44d789bde2e` |
| `v2/addenda/58y56_21/run.py` | `8d4d360e3d9b73893a7e5a7bd4e45e80a218661efd09a863d60e2349c781e786` | `fad1fc4067c8d93e19763eac684fe0039d8e56c167aeb657b59c3f290eb026d7` |
| `v2/addenda/r2_supplement/PREDECLARATION.md` | `f00610444fff36a333c9a81f08a3393a47dae1c18f7d73579af1fcaf59cffffb` | `1625233543788de3df3c7dba87b9be16f382901b14d2cb99f737b7d0b3fd59c9` |
| `v2/addenda/r2_supplement/RESULTS.md` | `16a0fab832f988d10d724e16d537533e885bc80554b2b932782ef08aed0fef71` | `23651f8b04a72b2d7c2683b89b476aa204fec060bfe1861f66220ce0ba8e51ab` |
| `v2/addenda/r2_supplement/hashcheck.py` | `36abfbe7ff411483207f96f30e1d3a5d9c5fce043ebd2d574c482cbdfaad2cdf` | `ceea67aa283ead9ffb7252d81740c1a4c3bc40e3b633f737605b5a235fa8cb9b` |
| `v2/bright_hosts.py` | `07556052411ce1a6f09ecf3a7a0cfb5695532f0a863e43afb8b027563170ef2f` | `9af50a227bb71311b62fca093b4206b1a53f5ad54734ebfd0abb891a1df5329b` |
| `v2/coverage_assert.py` | `2158ccf72903e46dc7df4e64a3dd5c2d9e178cb524e17126ee2659eb0cb8f5ab` | `fd3748228cedcba95f66927596a1b8194ed9a06e08c898859f2789f13fd15bcd` |
| `v2/eclipse_hosts.py` | `9c263309756ef5546c9fedb8e6e717d8aeaaabca6ac7fa48628b5a2d63426126` | `c3d6ea1e1d3f0f888bd8b0f0a7a5d6ade09ee966e4ee894ab1e42f432e5e4271` |
| `v2/ranked_v22.py` | `b0383dec98efbf577e4075f7feba6c1f07516773e223f5bfb0278c9ab118f385` | `103dc494295377337b0be4a892f3df4802fd1549f50b303ef5ef2de90ce380ba` |
| `v2/results/ranked_v22.json` | `0bae55514e445b596aa454191a09ae13a3129031e6ab0c71c3eb5a21dc365df7` | `8b5706b35c9b47bf43c869f501fad0aea240e8d0cd27250bf00e706a1a684817` |
| `v2/results/ranked_v22_merged.jsonl` | `8308f8e9708b3340464b7cdfab4e7efb150430ff79f2b538dbcf8af956021a74` | `4133d7bae3e4df32d03a8867c07e2f787827f460d18696a3252a483de5bd2188` |
| `v2/results/ranked_v22_r2.json` | `dbabd391bf54bce822fa71d81152d5c053ee48756c08607e99b49b8e9fdfe1d3` | `d60f2d1c73c6c21c6e9ce2504758030682f4babdd1e3b6f5c05df951fd2e6a66` |
| `v2/results/ranked_v22_r2_merged.jsonl` | `93620876d4662c988202271fce0059e252b3ceea321dbfbd4b72dea54fe8624d` | `70c9b6fb03078b6228543ff99b8498e5b8a58483d0be64edaa98827972a09ee7` |
| `v2/results/ranked_v22_r2_supplement_20261213.json` | `3988cbec0962d93ca37c12b4bda7e6285411cbb35289864f1c14a672b6fc1764` | `212bfdacc55bdd9382e2ce7f8334de6134a244c1b26af24169ed4b46bf357b6c` |
| `v2/results/ranked_v22_r2_supplement_20261213.jsonl` | `669d5bbf215154657fa02a3c090252fa5091c6448128f6b9b824c3f0841ecbea` | `7f2dea3a74d345a6c42081dde2d1b371534b735428064aceee8365e0d0786293` |
| `v2/results/ranked_v22_r2_supplement_20261213_merged_view.json` | `8b6598118ef0210a6f007d7880199382096c3754b062c0fc3f7c572574e61417` | `130c548160d9bf61a37238d81182d11a4915f02aebbcdfd209e5ace13a43786d` |
| `v3/PIXEL_SIGNATURES.md` | `65f9b4530386e0615331890da6212ef3b96c168fed3e1e1c6fe5e9e4063753b1` | `e3e1216fb3013f8e21638cd39bbce1e52ca353f4661783e8fd39d31733c0ff1a` |
| `v3/PORT_NOTES.md` | `b70fa8980bad3e214e0af9f82f0f6ffdf75348a848d1cfef7cb436de5748fad0` | `19254aee879d2d5beff8b1b15a5312213121ff8f8e0d1ad96656250a034828d7` |
| `v3/PREDECLARATION_v3.md` | `4a05c8c3fd046b650c1bedb1a1874a331cf139b8719d6aae02477ca2693112b2` | `a8c90c0132865240162a8c19a589a126f9901070b687eae3f82a991672f11b7c` |
| `v3/V3_NOTES.md` | `85649c823a183ecf7e851eb140cbe19d7b9a3670f8029a9c25d76a9ea072896b` | `f3eb5cc4d429442eed958eb0433b721a1b01e660bf3294ce9fc822493da9ab88` |
| `v3/ports/core_cross.py` | `cfd5693800c7c48d3e189eba64137a3728c16df3e9fd31733c1c4eeda135ec56` | `0fbb597a686c0e7cfb8f731d02973e2b1b1ca6bbc708c5c54c0bd55af9849d7b` |
| `v3/ports/crossconv.py` | `8b1db2d918ab222df0737a80cad70104491a9b6493fb70869081ac3fda1f05dc` | `06ab1e25f745c81822019cfcfece9a66059b2e552522420d66c2c9f525f2706e` |
| `v3/ports/dust.py` | `cbb3b7928594fe23e85ab5135ce600960068c4dd910e427a2d90960cb591af11` | `11a1eee5671005f0cfe415c40a8dee183bf4d3fff667185f6c780bb4ea97cbfe` |
| `v3/ports/parity.py` | `c0078c325460c2eacddf41e68a2726bf0297c22390ff2d29cc594679bbf66f13` | `be10b296f7020eea0311263cd605388b50dd0cb5e6d6a6a8b9d62fa854a8c9eb` |
| `v3/ports/rival.py` | `b7b5ad8ca85af2539948fbf6203004c4477eb1c6f82fdff594d1c8f3b911c9ba` | `93b1a63a060123cdad3eb438cfb7067309b4c9b9edccac6595606c24164f8b58` |
| `v3/ports/sector_host.py` | `0ffbff4d2d4e7202e48d2accb90fab6970fd6fc6112ad249ffafc7d577a15015` | `b5386dd54eaaee33a4ba8c3544c9f139af462e3767f196d0f78864cb2d754d1b` |
| `v3/ports/test_ports.py` | `cceebfed01f25984ac078bde825a00f70e5d4ff4b84e8fd6464a50e5294eab93` | `2aacff7ba25ce6acd2129340cbc55c8a2bf71d9ed0d2701e88227484c8334399` |
| `v3/results/field_v3_final.jsonl` | `dc3dda7769f422629d4f98892f707edf8e988902a9eb7a72cb59ac3210790e04` | `bb3a345c5aa02c223bad1404222963bf4ef6b06bf8add240f3608f5292afbfee` |
| `v3/signatures/results/S7_RETEST.md` | `268d7e16348c62efe38c7282966b79cd22800d77a0c057f8ec9e465147e1868c` | `34db68aae344ef360dde5f14450f5e66efd2f0398746aa44f5d6c95fb18b24c5` |
