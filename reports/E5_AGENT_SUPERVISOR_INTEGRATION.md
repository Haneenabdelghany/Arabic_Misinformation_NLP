# E5 Agent Supervisor Integration

The Master Notebook runtime function `run_agentic_verification` accepts `e5_track` and `finetuned_e5_checkpoint`. Retrieval construction accepts the selected track explicitly and refuses silent fallback.

## Behavior

- TF-IDF remains the default lexical path.
- Dense E5 requires `DENSE_ALLOW_DOWNLOAD = True`, authorization, and a pinned frozen revision.
- A fine-tuned track requires a separate non-empty checkpoint identifier.
- The report receives model track, model name, revision, checkpoint identifier, and retrieval status metadata.
- Retrieval failures remain failed/blocked states; no evidence is fabricated.
