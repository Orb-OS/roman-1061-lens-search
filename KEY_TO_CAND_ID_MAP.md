# "key" → "cand_id" rewrite: map of old to new sha256 (13 Dec 2026), instructed by Ops

## Why this branch exists

Branch `claude/roman-lens-search-r3` replaces `claude/roman-lens-search-12267c`, which trips the repo's history-wide secret scan.

The cause is result files that store host ids (for example `054m53x61y55_83`) in a JSON field named `"key"`. gitleaks' generic-api-key rule flags these. All 66 hits were false positives.

An earlier attempt, branch `-r2`, was never pushed. It is kept as it is, for Josh to decide on.

## How the branch was built

- The experiment tree was brought across from the old branch's commit `b6dcaa7d` as files, not commits.
- Every committed result file with a `"key"` field was rewritten through `recid.to_disk`, so the field is now `"cand_id"`. There are 19 such files.
- Each rewrite was checked: `to_disk(old) == new`. Content is otherwise identical.
- `recid.from_disk` maps either name on read, so code that loads these files through it is unaffected.

## Effect on cited hashes

A sha256 cited for one of these files in a document written before this rewrite refers to the old bytes; the map below gives the new hash. For example, the frozen r2 merged JSONL `55619060…` is now `93620876…`.

The full 64-character values are in `KEY_TO_CAND_ID_MAP.json`.

| File | Old sha256 | New sha256 |
|---|---|---|
| review_records/bar_validation/data/diag_ring.jsonl | 970b15be | 3a5a3ca8 |
| review_records/bar_validation/data/false_s0.jsonl | d016e84a | 9f85a6c7 |
| review_records/bar_validation/data/false_s1.jsonl | 7327a389 | 4ad45c16 |
| review_records/bar_validation/data/known_L003345.jsonl | 54df2aee | 8f166363 |
| review_records/bar_validation/data/known_L013749.jsonl | a8d22740 | 8c69ad3c |
| review_records/bar_validation/data/offset_d7_A_L003345_2a_source.jsonl | 3c73d75c | 7a82bef5 |
| review_records/bar_validation/diag_ring.jsonl | 970b15be | 3a5a3ca8 |
| review_records/bar_validation/false_s0.jsonl | d016e84a | 9f85a6c7 |
| review_records/bar_validation/false_s1.jsonl | 7327a389 | 4ad45c16 |
| review_records/bar_validation/known_L003345.jsonl | 54df2aee | 8f166363 |
| review_records/bar_validation/known_L013749.jsonl | a8d22740 | 8c69ad3c |
| review_records/bar_validation/results.json | 7bdea6f4 | abd5fb66 |
| review_records/edge_coverage/edge_coverage_results.json | 685defa2 | d43bf7a8 |
| review_records/v2conf/c_verify.json | ecfaea6c | f176fbfc |
| review_records/v2conf/rescore_C_coadds.jsonl | 6c399233 | 657694c3 |
| v2/results/ranked_v22.json | 3d426547 | 0bae5551 |
| v2/results/ranked_v22_merged.jsonl | 6ee7d5d3 | 8308f8e9 |
| v2/results/ranked_v22_r2.json | 43ad3f3d | dbabd391 |
| v2/results/ranked_v22_r2_merged.jsonl | 55619060 | 93620876 |

## Check after the rewrite

`v2/coverage_assert.py`, run on the rewritten r2 merged JSONL plus the supplement, still passes: 106/106 cells and 651/651 canonical v1 flag ids.

## Limit

A script that reads `"key"` directly from one of these files, rather than through `recid.from_disk`, would need the field name changed to reproduce its output. Which scripts do so is UNVERIFIED.
