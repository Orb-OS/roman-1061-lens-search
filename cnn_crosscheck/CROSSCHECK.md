# CNN cross-check columns (13 Dec 2026; revised after pack review rounds 1 and 2)

Cross-check only. The CNN never re-ranks the v2.2 list and makes no discovery claim.
A is the pretrained model (epoch 45, weights 248bf00e…); B is the fine-tuned model (weights 074fa343…).
**The choice between A and B is post hoc, made on 7 catalogued lens candidates and not validated.**

## How to read

- p_lens is the CNN's lens score with 8-fold test-time augmentation, on a balanced (prior 0.5) scale.
  It is not the probability that an object is a lens.
- A's p_contam is not meaningful: the pretrained model never trained its contaminant output.
- B's contaminant class was trained on real hosts from this field, including many hosts in the candidate lists
  (see Training overlap). It sends 3 of the 7 catalogued lens candidates to contaminant.
- Scores are joined by (cell, catalogue label), then by position within 1.0": 8 rows are CNN field objects scored under a neighbouring skycell's ID; they carry that object's scores.
- Training membership is matched by sky position within 1.0" across overlapping skycells, not by catalogue ID.
- 'gated' is the v2.2 stage gate, not the T = 5000 threshold.

## Inputs

- A: plan 63d8a97293a50ad77acd0c1155d55ec81d8aacf3dac5749a7aaa84745f239c94, scores sha256 b8623916bb172fcdff156d5ad4c1ee823a738358ad6a9983321200901b4db23d
- B: plan 06e73fa89e1712e8d63836f9906940f6561d030ea3fde0baf77b32ac0afc828a, scores sha256 325477663f06437fbea4f4f3a4d5f3d0ca28af039dea7cbffec3240aa7b0e845
- Merged view sha256 2c59208d51446a9a46c843802ebda18ad1d2f1ba77c1b429fff81ceec2f675c2
- Training shards (match both returns' status): cnn-hostmeta.npz 85efbdbcc9fb1c2af27bcecad31891e51f9bac3635946316b42801acbe570ffd, cnn-population.npz 7be01c32ebce5e7f8714ef9352366930e0eb6604dfef17dd75b6c5772fa7e695, cnn-real.npz cfe23dd4f621fbf5db6cd0590b109f0c854c671cae954786f15062678d99f090
- CNN field: 10102 objects in 17 cells. Each model returned 10101 numerical scores; 054m53x63y57_28 has no score in either.

## Coverage and training overlap (empirical list)

- 112 rows; 104 in the CNN field, all with CNN scores; 107 with a numerical v2.2 score; 100 with both.
- Of the 104 in the CNN field: 65 were pretraining hosts (52 train split, 13 validation split); 57 were fine-tune hard negatives (model B's contaminant training set). 71 were seen in training by at least one model.
- Over all 112 empirical rows, in the field or not: 65 pretraining hosts, 65 B hard negatives, 79 seen by either.
- Fallback list: 525 rows, 8 in the CNN field (all by position); 6 pretraining hosts and 317 B hard negatives; 15 of its top 20 were seen by either model.

## Agreement

- A against B, p_lens over 10101 objects: Spearman +0.733.
- v2.2 ranking statistic against CNN p_lens, empirical rows with both scores (n = 100): A +0.054, B -0.098.
- The same, on hosts the model never saw in training: A -0.166 (n = 38), B -0.083 (n = 33).
- Highest p_lens in the empirical top 20: A 0.323, B 0.082. No empirical top-20 row reaches 0.5.

## Empirical top 20 with both columns

| # | cand_id | v2.2 statistic | θE (") | A p_lens | B p_lens | B p_contam | seen in training |
|---|---|---|---|---|---|---|---|
| 1 | 054m53x63y58_66 | 9094 | 0.28 | 0.053 | 0.082 | 0.064 | no |
| 2 | 054m53x61y55_83 | 6898 | 0.47 | 0.050 | 0.003 | 0.988 | pretrain val |
| 3 | 054m53x61y61_237 | 5743 | 0.47 | 0.002 | 0.004 | 0.919 | no |
| 4 | 054m53x61y55_53 | 5199 | 0.57 | 0.231 | 0.059 | 0.817 | pretrain val |
| 5 | 054m53x61y55_214 | 4920 | 0.43 | 0.005 | 0.002 | 0.988 | pretrain val |
| 6 | 054m53x61y59_277 | 4915 | 0.97 | 0.113 | 0.006 | 0.990 | no |
| 7 | 054m53x61y55_56 | 4630 | 0.84 | 0.323 | 0.010 | 0.939 | pretrain val |
| 8 | 054m53x62y63_217 | 4593 | 0.48 | 0.017 | 0.008 | 0.966 | pretrain val |
| 9 | 054m53x59y66_39 | 4530 | 0.77 | 0.085 | 0.003 | 0.986 | pretrain, B hard negative |
| 10 | 054m53x62y63_152 | 4481 | 0.73 | 0.257 | 0.002 | 0.995 | pretrain val |
| 11 | 054m53x59y63_47 | 4313 | 0.49 | 0.167 | 0.008 | 0.975 | pretrain, B hard negative |
| 12 | 054m53x61y59_221 | 4013 | 0.57 | 0.006 | 0.006 | 0.980 | no |
| 13 | 054m53x61y55_144 | 3823 | 0.35 | <0.001 | 0.009 | 0.781 | no |
| 14 | 054m53x59y61_69 | 3822 | 0.96 | 0.208 | 0.008 | 0.978 | B hard negative |
| 15 | 054m53x61y55_160 | 3350 | 0.56 | 0.244 | 0.002 | 0.995 | no |
| 16 | 054m53x61y59_254 | 3190 | 0.53 | <0.001 | 0.002 | 0.992 | no |
| 17 | 054m53x59y61_55 | 3166 | 0.82 | 0.060 | 0.003 | 0.990 | pretrain, B hard negative |
| 18 | 054m53x59y61_47 | 3141 | 0.51 | 0.083 | 0.011 | 0.979 | pretrain, B hard negative |
| 19 | 054m53x61y59_238 | 2901 | 0.50 | 0.002 | 0.002 | 0.988 | no |
| 20 | 054m53x57y66_53 | 2834 | 0.93 | 0.257 | 0.014 | 0.949 | pretrain, B hard negative |

## Catalogued lens candidates (ECLIPSE, Euclid DR1)

| uid | A p_lens | B p_lens (leave-one-out) | B p_contam |
|---|---|---|---|
| EUCL-DR1-L013749 | 0.764 | 0.670 | 0.009 |
| EUCL-DR1-L011570 | 0.688 | 0.009 | 0.982 |
| EUCL-DR1-L012487 | 0.377 | 0.622 | 0.042 |
| EUCL-DR1-L003345 | 0.999 | 0.867 | 0.133 |
| EUCL-DR1-L016185 | 0.887 | 0.660 | 0.284 |
| EUCL-DR1-L007887 | 0.450 | 0.153 | 0.615 |
| EUCL-DR1-L011565 | 0.971 | 0.199 | 0.799 |
