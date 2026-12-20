# Arabic Misinformation NLP — Clean Submission Copy

**Phase G.1 status: `PHASE_G1_PARTIAL — UNRESOLVED DEPENDENCIES REMAIN`.**

This directory is a separate source-and-evidence staging snapshot, not a self-contained runtime or a security certification. It is not authorized for model execution. The authoritative project remains outside this directory and was not modified by Phase G.1.

## Notebooks

| File | Actual source cells | Scope |
|---|---:|---|
| `Arabic_Misinformation_Agentic_Pipeline_overnight.ipynb` | 204 | **The single complete project notebook, and the submission entry point.** Contains Shaza's speech pipeline, Jana's evidence path, Haneen's analysis handoff, the Supervisor/report path, the supporting training subsystem, and the overnight augmentation, calibration, embedding, arm-comparison and AraFacts cells. |
| `Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb` | 151 | Retained only as a test fixture: `multi_agent_contracts.NOTEBOOK`, `tests/notebook_test_support.py`, `tests/test_notebook_runtime_integration.py`, `tests/test_notebook_stance_baseline.py` and `tests/test_shaza_asr_security.py` load it by filename. Its filename is historical; its 151 cells are a strict subset of the overnight notebook. It is not a project notebook and not a second submission artifact. |

This consolidated copy contains one project notebook. `Arabic_Misinformation_Agentic_Pipeline.ipynb` (193 cells) was removed because all 193 of its cells are present, in the same order, inside the overnight notebook (31 of them in a newer revision); the overnight notebook also carries 11 cells that exist nowhere else. Removing it dropped no content. The Phase E and Phase G.1 audit reports under `reports\` and `results\` still name the removed file because they record the earlier staging snapshot.

The source guide is in `NOTEBOOK_STRUCTURE.md`; Shaza's current notebook ASR path is described in `ASR_CONFIGURATION.md`. The separate `haneen_speech_pipeline.py` was excluded because it is not imported by these notebooks and must not be mistaken for Shaza's implementation.

## Environment and dependencies

`requirements.txt` records the pinned Python 3.12 Windows environment. `requirements-gpu-windows.txt` is a GPU supplement. These files do not provide the external data, audio, model weights, checkpoints, or network access used by optional agentic retrieval. No package installation or runtime check was performed for this staging copy.

The active notebook path depends on project-local `safety_policy.py` and `haneen_phase1_extension.py`. The overnight notebook additionally uses `passage_input.py` and `verdict_layer.py`. `haneen_evidence_retrieval.py` is a separate utility, not the active notebook's imported retrieval module. See `reports\phase_g1\SOURCE_DEPENDENCY_AUDIT.md` and `reports\phase_g1\MODULE_USAGE_MAP.csv`.

## Required artifacts not included

- Local AraStance/AraFacts source and processed exports, approved membership manifests, canonical index, and related private data under `data\`.
- FLEURS/local audio under `audio\`.
- Whisper, stance/NLI, and dense embedding model weights/checkpoints.
- Local credentials, caches, and machine-specific runtime artifacts.

These were not traversed, inspected, or copied. Their absence means this package cannot run end to end. No Test data was accessed or inferred from.

## Safety and execution boundaries

- The staged `safety\authorization_registry.json` is unchanged and contains no active authorization. The code expects registry schema version 2, while the existing empty registry records schema version 1. Protected model operations must therefore remain blocked.
- Do not use **Run All** or execute training, checkpoint selection, ASR, inference, evaluation, or live-agent cells. Configuration flags are not authorization.
- Do not create grants, modify the registry, manually adjudicate disputes, change labels, or use Test data.
- The `results\` directory preserves selected Phase A–F evidence. Those historical reports are not commands to rerun their scripts.
- No tests or notebook cells were executed for Phase G.1. The Phase F mocked ASR tests are historical evidence, not a production-security guarantee.

## Included project evidence

Selected Phase A–F reports, manifests, and scripts are retained under `results\`. Phase G.1's source audit, file usage map, staging exclusions, and integrity report are under `reports\phase_g1\`.

No end-to-end readiness or security closure is claimed. Dense embedding weights remain deferred; no authorization was granted.
