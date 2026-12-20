# E5 Checkpoint Separation Audit

## Separation rules

- Artifact: `frozen_e5_baseline`
- Artifact: `finetuned_e5_improvement`
- The fine-tuned artifact must never overwrite the frozen artifact.
- The frozen track requires frozen parameter mode.
- The fine-tuned adapter requires a separate checkpoint identifier.
- The source-level notebook reports `FINETUNED_E5_CHECKPOINT = None` and refuses fine-tuned retrieval without a checkpoint.

## Verification result

Source-level separation is implemented and statically tested. No checkpoint is generated or published. The authorization registry remains unchanged and empty.
