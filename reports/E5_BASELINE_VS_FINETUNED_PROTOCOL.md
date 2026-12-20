# E5 Baseline versus Fine-Tuned Protocol

| Dimension | Frozen E5 baseline | Fine-Tuned E5 proposed improvement |
|---|---|---|
| Initialization | Verified pretrained E5 | Same verified pretrained E5 |
| Weight updates | None | Authorized only |
| Retrieval interface | Identical | Identical |
| Query/passage convention | Query/passage prefixes | Same prefixes |
| Evidence corpus | Approved Development and fixed corpus | Same corpus |
| Metrics | Recall@K, Precision@K, MRR, nDCG@K | Same metrics |

## Fair comparison rules

- Freeze train/validation membership and exclusion policies.
- Never train on validation records.
- Never tune or select checkpoints on Test.
- Exclude historical 814 augmented rows.
- Exclude conflicts and approved near-duplicate policies.
- Evaluate both tracks on identical judged pools and passage candidates.
- Report paired differences and uncertainty without inventing superiority.
- Keep frozen weights and fine-tuned checkpoint separate.

## Data protocol unresolved

Valid query-positive-negative retrieval pairs are not established. AraStance stance labels alone are not assumed to define retrieval relevance. A future protocol must record pair provenance and forbid Test access.
