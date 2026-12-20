# E5 Adapter Interface

The reusable implementation is `e5_adapter.py`.

| Interface | Contract |
|---|---|
| `encode_query(claim)` | Returns a 2-D normalized embedding matrix; requires an injected authorized backend |
| `encode_passages(passages)` | Validates non-empty strings and returns a 2-D normalized matrix |
| `encode_batch(texts, kind)` | Accepts only `query` or `passage` |
| `similarity(query, passage)` | L2-normalized cosine matrix; rejects dimension or zero-vector mismatch |
| `rank(claim, passages, top_k)` | Preserves passage, source, provenance, similarity, rank, and status |
| `identification()` | Reports model, prefixes, pooling, normalization, limits, and authorization status |

The adapter does not load weights, download models, or execute inference. An encoding backend is injectable for synthetic tests only.
