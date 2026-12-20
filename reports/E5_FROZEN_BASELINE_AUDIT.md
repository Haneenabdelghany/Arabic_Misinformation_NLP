# E5 Frozen Baseline Audit

## Existing source behavior

- The Master Notebook defines `intfloat/multilingual-e5-base`.
- `E5Encoder` uses `query: ` and `passage: ` prefixes, mean pooling, L2 normalization, 512 maximum tokens, and batching.
- `DenseRanker` computes cosine similarity and uses the existing retrieval passage contract.
- The runtime default remains TF-IDF. E5 is selectable only through the RRF dense method.
- `DENSE_MODEL_REVISION` is `None`; therefore a real frozen baseline is not pinned or currently executable as a reproducible baseline.
- `DENSE_ALLOW_DOWNLOAD` is false.

## Baseline correction

- The notebook now defines `FROZEN_E5_TRACK = "frozen_e5_baseline"`.
- Dense retrieval requires an explicit E5 track and refuses execution when the model revision is not pinned.
- The frozen configuration requires parameters to remain frozen and has no fine-tuned checkpoint in the baseline path.

## Historical evidence

The notebook's historical dense-comparison values and frozen E5 + Logistic Regression experiment are not claimed as a completed new frozen-retrieval evaluation. The E5 revision was not pinned in the historical comparison.
