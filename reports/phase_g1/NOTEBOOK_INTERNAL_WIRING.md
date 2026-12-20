# Active Notebook Internal Wiring

## Notebook inventory

Cell counts below were obtained from source-only parsing. The saved output fields were skipped.

| Notebook | Cells | Runtime shape |
|---|---:|---|
| `Arabic_Misinformation_Agentic_Pipeline.ipynb` | 193 | Primary annotated agentic notebook. Includes Shaza, Jana, Haneen, the autonomous Supervisor/report path, and the supporting training subsystem. |
| `Arabic_Misinformation_Agentic_Pipeline_overnight.ipynb` | 204 | Agentic notebook plus overnight-specific augmentation, calibration, embedding, arm-comparison, and AraFacts cells. These extra cells are not part of the safe submission run path. |
| `Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb` | 151 | Filename is historical; it contains 151 cells. It has the core Shaza/Haneen/Jana path and a resumable internal orchestrator, but not the full agentic Supervisor/report path. |

The three notebooks are distinct implementations, not interchangeable entry points. The active copies were staged byte-for-byte; this audit did not decode, display, or hash saved outputs.

## Shared local imports

- `mig-project-helpers` (cell index 11 in all three) imports `safety_policy` and `haneen_phase1_extension`; its `source_lookup` delegates to the central approved-membership helper.
- `mig-speech-pipeline` (cell index 46 in all three) defines Shaza's in-notebook `SpeechPipeline`, `load_local_cpu_model`, and `_require_shaza_asr_authorization`. Phase F's `ASR_EXECUTION_PATH_AUDIT.md` documents the protected ASR call boundaries.
- No active notebook imports `haneen_speech_pipeline.py`. It is not a substitute for Shaza's implementation.
- The notebook cells define their shared contract types inline. `multi_agent_contracts.py` is used by the separate `haneen_evidence_retrieval.py` utility and by `verdict_layer.py`, not as the notebook's shared-contract import.

## Shaza -> Jana -> Haneen flow

1. Shaza's base adapters are in cells `a1bf5209` (index 64), `5f20ac14` (68), and `b4fccad7` (78). The first two notebooks also define `run_input_agent_autonomous` in `agentic-shaza-autonomous` (index 83); the reorganized notebook does not contain that agentic adapter.
2. The runtime orchestrator is `runtime-orchestrator` (index 101 in the two agentic notebooks; index 94 in the reorganized notebook). It calls Shaza's autonomous entry point where present, then routes a validated handoff to evidence and analysis helpers. The reorganized notebook additionally exposes `resume_notebook_verification`.
3. Jana's source-backed corpus entry is `validation-retrieval-corpus` (index 111 in agentic notebooks; 104 in the reorganized notebook). It uses the project-approved source lookup and partition-linked corpus construction. Agentic notebooks add candidate ranking and online escalation; the reorganized notebook is not documented as having that Supervisor behavior.
4. Haneen's lazy model handoff is `haneen-stance-handoff` (index 98 in agentic notebooks; 91 in the reorganized notebook). Model weights are not in staging, and no loader or inference was invoked.
5. The first two notebooks define `AutonomousSupervisor` in `agentic-supervisor` (index 146) and `run_agentic_verification` in `agentic-report` (index 148). `agentic-live` (index 164) contains the opt-in live invocation. These definitions were read but not executed.

## Training and optional paths

The training/checkpoint subsystem begins near the end of each notebook (for example, `haneen-full-data-run-standard`: index 184 in the primary notebook, 186 overnight, and 142 in the reorganized notebook). The configuration includes enabled training/selection flags, so a notebook UI flag is not an adequate safety boundary. The central policy and empty registry deny protected execution. Do not use Run All or invoke training, selection, evaluation, ASR, or live-agent cells in this staging phase.

The overnight notebook additionally contains cells `overnight-augmentation`, `overnight-calibration`, `overnight-embedding`, `overnight-arm-comparison`, and `overnight-arafacts`. They are not represented as a supported required workflow in the staging README.

## Execution status

No cell or notebook was executed. This is a static wiring map only; the copy does not establish that local data, dependencies, or checkpoint files are present or that runtime behavior succeeds.
