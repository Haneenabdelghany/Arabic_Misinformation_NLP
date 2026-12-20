# Phase G.1 Dependency Audit and Clean Submission

**Status: `PHASE_G1_PARTIAL — UNRESOLVED DEPENDENCIES REMAIN`.**

The source-only audit and separate staging copy are complete. The staged package is a review snapshot, not a self-contained or end-to-end runnable submission. Required data, audio, and model artifacts remain external; the real authorization registry is empty, so protected model operations remain unavailable.

## Scope and outcome

- Repository baseline: branch `main`, HEAD `e245b96d4b1336b551de452c3190caeabe34edf9`; the captured pre-existing Git status had 321 entries (12 modified and 309 untracked). Existing changes were preserved.
- The metadata inventory covers 475 files outside `data\`, `audio\`, `.git\`, caches/environments, and submission staging. The excluded data/audio trees were not traversed, listed, opened, copied, or hashed.
- The staging copy is `submission\clean_submission_20261220T124916Z\`. It includes the three active notebooks as raw copies, current source/configuration, tests as files only, and the selected Phase A–F evidence directories.
- Saved notebook outputs were not decoded, displayed, or independently hashed. Notebook source cells were read with `notebook_source.read_notebook_sources`, which skips output values; source IDs and cell counts were compared after copying.
- No tests, notebooks, model code, training, inference, transcription, or evaluation were executed. No dependencies were installed. The authorization registry was only read; it remains schema version 1 with an empty `active_authorizations` list.

## Deliverables

1. `SOURCE_DEPENDENCY_AUDIT.md` — source-level local and external dependency graph.
2. `MODULE_USAGE_MAP.csv` — file-by-file purpose, dependencies, execution status, category, and staging disposition.
3. `NOTEBOOK_INTERNAL_WIRING.md` — actual active notebook cells, entry points, and differences.
4. `STAGING_CONTENTS_AND_OMISSIONS.md` — included/excluded inventory and reasons.
5. `REPRODUCIBILITY_AND_VALIDATION.md` — baseline, safe checks, evidence limits, and outstanding dependencies.
6. Staging `README.md`, with corrected environment, safety, and run-boundary guidance.
7. Staging `NOTEBOOK_STRUCTURE.md` and `ASR_CONFIGURATION.md`, updated to describe the current notebook implementations.

`FILE_INTEGRITY_REPORT.json` records the copy/source-only checks and exclusions.

## Main dependency findings

- All three active notebooks directly import `safety_policy` and `haneen_phase1_extension` from project source. They rely on local datasets, membership manifests, and policy artifacts that are not in the stage.
- The overnight notebook also imports `passage_input` and `verdict_layer`; the 110-named reorganized notebook does not contain the full agentic Supervisor/report cells.
- `haneen_evidence_retrieval.py` is a separate utility, not an import used by the active notebooks. It depends on `haneen_phase1_extension`, `haneen_phase1_validation`, `safety_policy`, `multi_agent_contracts`, and scikit-learn.
- Shaza's active ASR implementation is the in-notebook `SpeechPipeline` in `mig-speech-pipeline`; the separate `haneen_speech_pipeline.py` is not imported by the active notebooks and is omitted from staging.
- The project's pinned Python 3.12 requirements do not supply the external datasets, audio, checkpoint weights, or network access required by the runtime.

## Unresolved dependencies and limits

The following are intentionally not staged or accessed:

- AraStance/AraFacts source and processed data, membership exports, canonical index, and related manifests under `data\`.
- FLEURS/local audio under `audio\`.
- Model/checkpoint binaries, including Whisper, the Haneen stance/NLI checkpoint, and dense E5 weights.
- Local credentials, private artifacts, caches, virtual environments, backups, and generated runtime outputs.

The real registry at `safety\authorization_registry.json` is unchanged and empty. The source policy expects registry schema version 2, while the real file records schema version 1; regardless, the empty registry grants no operation. No grant was created or activated.

Phase F's Shaza-specific synthetic pass is historical evidence only. It is not production certification, does not secure arbitrary Python execution in the same process, and does not resolve the deferred dense-embedding-weight finding. No Phase G.2 work or end-to-end execution was performed.
