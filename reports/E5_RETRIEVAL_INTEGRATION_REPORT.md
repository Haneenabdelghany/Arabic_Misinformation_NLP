# E5 Retrieval Integration Report

## Source integration

- The existing notebook's `E5Encoder` and `DenseRanker` remain source implementation for an optional dense ranker.
- `DENSE_ALLOW_DOWNLOAD` is now `False`.
- `JANA_RETRIEVAL_METHOD` remains `tfidf`, preserving the deployed source behavior.
- `E5Adapter` provides a separate reusable interface and synthetic ranking support.
- Semantic similarity is separate from factual support: passages may support, contradict, contextualize, or not resolve a claim.

## Retrieval record

The adapter ranking record retains original claim, passage text, source URL/identifier, provenance, semantic similarity, retrieval rank, and retrieval status.

## Blocked behavior

With an empty authorization registry, no real backend is available. E5 rankers must fail with an explicit unavailable/authorization status rather than manufacturing evidence.
