# E5 Dual-Track Changelog

## Modified Master Notebook

- Original: runtime defines one dense E5 ranker and defaults to TF-IDF; model revision is unpinned and no explicit dual-track route exists.
- Issue: frozen versus fine-tuned retrieval is not modeled distinctly; reports do not carry selected track metadata.
- Correction:
  - Added `FROZEN_E5_TRACK`, `FINETUNED_E5_TRACK`, and `FINETUNED_E5_CHECKPOINT`.
  - Added explicit `e5_track` and `finetuned_e5_checkpoint` arguments to the runtime retriever and Supervisor entry point.
  - Dense construction rejects missing pinned revisions and unavailable fine-tuned checkpoints.
  - Added report retrieval metadata fields.
- Affected notebook cells: `agentic-rankers`, `agentic-report`/`run_agentic_verification`, `e5-report-integration`.
- Validation: notebook JSON parsed successfully; seven dual-track/mock tests passed.

## Modified source files

- `e5_adapter.py`: added frozen/fine-tuned track configs and ranked-passsage track metadata.
- `user_report.py`: added `retrieval_metadata` and Markdown display.
- `USER_REPORT_SCHEMA.json`: added retrieval metadata schema.
- `tests/test_e5_adapter_and_report.py`: added track/checkpoint/report metadata mock tests.

No model execution, fine-tuning, Test access, authorization registry change, commit, or push was performed.
