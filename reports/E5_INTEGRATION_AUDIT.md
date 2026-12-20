# E5 Integration Audit

## Verified design

- Existing notebook E5 code is `intfloat/multilingual-e5-base`, with query and passage prefixes `query: ` and `passage: `, mean pooling, L2 normalization, 512-token limit, and batch size 32.
- The model is documented in the existing notebook for dense multilingual retrieval and is suitable for Arabic evaluation, but it has not been loaded or used for real retrieval in this work.
- The historical frozen E5 + Logistic Regression result is a baseline; it is not evidence that E5 is integrated into the Agent execution path.
- The existing runtime default is `tfidf`. Dense retrieval is optional and must not change the current source path.
- The authorization registry contains no active grants. Downloads, model loading, and inference remain blocked.

## Existing responsibilities

- Jana retrieval preserves partition, corpus fingerprint, source references, passages, ranks, and status.
- Haneen remains responsible for stance/NLI analysis.
- The verdict layer remains responsible for abstention and the existing factual-verdict vocabulary.
- The Supervisor preserves status and errors across components.

## Remaining evidence gap

No actual model loading, embedding generation, retrieval evaluation, or held-out performance claim was performed. The 814 augmented rows remain excluded.
