# E5 Notebook Migration Audit

The full `e5_adapter.py` implementation was copied into `notebook-migration-e5-adapter`. The existing notebook E5Encoder and DenseRanker remain in `agentic-rankers`.

## Track design

- Frozen baseline track: `frozen_e5_baseline`; parameters remain frozen.
- Fine-tuned improvement track: `finetuned_e5_improvement`; separate checkpoint required.
- TF-IDF remains a separate lexical baseline.
- No model is loaded or downloaded.
- `DENSE_ALLOW_DOWNLOAD` remains false.
- `DENSE_MODEL_REVISION` remains unpinned; actual frozen retrieval cannot be called reproducibly in this state.
- No fine-tuned checkpoint or retrieval supervision pair construction is fabricated.

## Remaining blocker

Valid retrieval-supervision data, a pinned pretrained revision, authorization, and a separate fine-tuned checkpoint are required for actual execution.
