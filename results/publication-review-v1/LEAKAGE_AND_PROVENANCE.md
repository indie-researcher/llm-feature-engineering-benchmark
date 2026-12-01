# Leakage and provenance review (pre-publication)

Status: preliminary code review; manual sign-off required. Passing hashes, split checks and selection replay do not establish that the datasets are free of unavailable predictors. This document distinguishes observed controls from residual risks.

| Scope | Observed design | Residual risk / required disclosure |
|---|---|---|
| Historical TalkingData census | Full-window count/distinct and next-event time gaps | Batch/transductive features, not online features. Do not combine numerical results with changed grammars as if identical. |
| Blind discovery and confirmation | Prior counts and shifted identifiers in the expanded grammar; next lags excluded in confirmation | Full-day identifier codebook, numeric ID rolls, historical negative subsampling; within-day retraining. Nov7 fresh only at original opening. |
| Saturation | Target separated from feature matrix; label-blind sampling; ordered events; strict prior counts, distinct counts, previous distinct-time gaps; same-time ties excluded; frozen selection replay | Features use sampled event streams, not complete production history. Full-file label-free coding and unknown raw-field provenance remain limitations. TD, Avazu and IEEE holdouts were previously inspected. |
| IEEE | Left-joined identity and transaction fields; explicit `isFraud` and transaction-ID exclusion in saturation | Raw engineered V/D/C and identity fields have unknown point-in-time semantics. Cannot independently certify raw-feature provenance. No production causality claim. |
| Transfer engineering | Earlier disjoint reference block for frequency/distinct maps and smoothed label rates; subsequent train/validation/holdout blocks; selection on validation | Different feature semantics from controlled experiments; hashing collisions, distribution drift and unknown raw-feature availability. No leaderboard counterfactual for unsubmitted arms. |
| TalkingData engineering | Hour-reset aggregation before negative subsampling; validation-locked choice; optional unlabeled test-supplement multiset matching | Full-hour counts and future gaps are transductive; supplementary input is not a real-time deployment setting. Check actual competition rules for permitted inputs. |
| Criteo | Row-position split because timestamps are absent; training mirror hash checked across phases | Publisher equivalence and original chronological row order not independently established. Refer to ordered-row splits, not verified chronological splits. |

## Required human checks

- Inspect the executed worker sources and repair notes against the frozen manifest, not just the generator scripts.
- Confirm target exclusion and timestamp availability for each dataset; inspect IEEE raw field descriptions and allowed test-supplement usage.
- Verify original Criteo training bytes/order against the publisher if obtainable; otherwise retain the explicit uncertainty. Test checksum is not evidence of training provenance.
- Confirm all previously inspected holdouts are labeled exploratory in the article. No new experiment is required by this checklist unless a material defect is found.

## Code navigation (line numbers in current local files)

| File | SHA-256 | Relevant lines (navigation only) |
| --- | --- | --- |
| benchmarks/saturation-v1/worker.py | 5d74d715c08b2fcbd4625909639ad9e2223fc74d822cd2aee0b014bd7404edfe | 20, 29, 41, 53, 57, 60, 62, 80, 114, 135, 143 |
| benchmarks/td-submission-v1/worker.py | c081cf7f687eb19c5c79ef5f7184d2853f9c880888e53f585971c6b82be18680 | 9, 31, 59, 89, 103, 106, 116, 134, 136, 149, 163, 174, 186 |
| benchmarks/transfer-submission-v1/worker.py | 79cf22ef13a98cc7107ce0e2cf68986c0f494a3fcd31fc0520728e9b11606965 | 98, 106, 124, 133, 141, 154, 155, 158, 160, 161, 163, 166, 169, 174, 194, 199 |
| benchmarks/mechanism-v1/worker_next.py | cc90ca2aaf27386e82ab8bd854c7807e2dc7a63613b2ac27b34666e8dbec72d4 | 30, 74, 76, 117 |

## Recorded Criteo source metadata

```json
{
  "test_md5": "94ccf2787a67fd3d6e78a62129af0ed9",
  "test_verified": true,
  "train_sha256": "f09ccdc7e76403030cd56455b8c16fde6a2ab73a9e3736a1563ffb0cd02d68fb"
}
```
