# Source Dependency Audit

## Method and boundary

This is a static source/configuration audit. Python modules were inspected as text and parsed for imports/definitions; the only project module imported for the audit was `notebook_source`, used as a source-only parser that skips saved output values. No application/runtime module was imported, and no dataset, notebook output, model, or test suite was accessed or executed.

`MODULE_USAGE_MAP.csv` records the 475-file metadata inventory outside the explicitly excluded `data\`, `audio\`, `.git\`, cache/environment, and staging trees. It does not enumerate individual data/audio entries.

## Local module graph

| Consumer | Direct local dependencies | Role and limits |
|---|---|---|
| Three active notebooks | `safety_policy.py`, `haneen_phase1_extension.py` | Embedded notebook implementations call the shared authorization/membership policy and approved source lookup. Runtime data and membership files are external to the stage. |
| Overnight notebook only | `passage_input.py`, `verdict_layer.py` | Overnight passage-input/experimental code and the report/verdict adapter. This does not make the overnight notebook interchangeable with the primary notebook. |
| `haneen_phase1_extension.py` | `safety_policy.py` | `source_lookup` (`:55`) maps only centrally approved Train/Development rows; it requires source files and policy membership assets. |
| `haneen_phase1_validation.py` | `notebook_source.py`, `safety_policy.py` | Read-only validation helpers and source-only preprocessing extraction; validation data and source exports are external. |
| `haneen_evidence_retrieval.py` | `haneen_phase1_extension.py`, `haneen_phase1_validation.py`, `safety_policy.py`, `multi_agent_contracts.py`, scikit-learn | Standalone lexical retrieval utility (`build_evidence_corpus`: `:168`, `retrieve_evidence`: `:257`); it is not directly imported by the active notebook cells. |
| `haneen_recover_arafacts.py` | `haneen_phase1_extension.py` | Separate write-once provenance/recovery utility; not a notebook setup step. |
| `eval_arafacts.py` | `safety_policy.py` | Standalone evaluation harness; it requires external input/provider configuration and was not run. |
| `verdict_layer.py` | `multi_agent_contracts.py` when available | Report-layer helper with a standalone fallback; imported by the overnight notebook. |
| `verify_notebook_flags.py` | `notebook_source.py` | Static notebook-source guard utility; not run in this phase. |
| Tests | Source modules and `tests\notebook_test_support.py` as declared by imports | Copied as test source only. No tests were run. |

`notebook_source.py` uses a streaming JSON reader and skips non-source notebook values. Its `read_notebook_sources` and `replace_notebook_sources` functions are defined at lines 217 and 225. No phase-G1 source edits were made to it.

`haneen_speech_pipeline.py` is a separate implementation and is not imported or delegated to by the three active notebooks. It has no import of the centralized safety policy. It is excluded from the clean stage as `LEGACY UNUSED VERIFIED` for the active notebook execution path; the authoritative source file remains unchanged.

## External runtime dependencies

- Python 3.12 on Windows x86-64 is specified in `requirements.txt`; the GPU supplement is `requirements-gpu-windows.txt`.
- Runtime imports include pandas, NumPy, scikit-learn/SciPy, PyTorch, Transformers, Faster-Whisper/CTranslate2/PyAV, and notebook/IPython packages. The exact pins remain in the staged requirements files; no packages were installed.
- ASR requires local audio and model cache/checkpoints. Haneen's model/NLI path requires a selected deployment pointer and local weights. Dense multilingual-E5 is an optional ranker with weights explicitly deferred.
- Retrieval and training paths require local data exports, group-membership manifests, canonical links, and policy artifacts under `data\` and `results\`.
- The agentic path can use `ddgs`, `trafilatura`, and network access. No online provider or external endpoint was called.

## Data and policy dependencies

`safety_policy.py` declares the pinned Train/Development sources, primary membership artifacts, and operation-specific data scopes. Its key entry points include `SafetyPolicy` (`:98`), `load_primary_rows` (`:521`), `authorized_run` (`:541`), `require_authorized_context` (`:549`), and `authorized_entrypoint` (`:568`). These definitions are evidence of source wiring, not a runtime test.

The staged `safety\authorization_registry.json` is the unchanged real registry: schema version 1, with no active grants. The code defines `REGISTRY_SCHEMA_VERSION = 2`; the mismatch is fail-closed and remains unresolved. No authorization can be inferred from the presence of the source code, and no model operation is permitted by this staging work.

## Limitations

Static import parsing cannot prove every runtime-dynamic import, optional package path, environment-dependent branch, or transitive third-party behavior. The active notebooks are intentionally not executed, so runtime import resolution, data availability, and model availability remain unverified. Historical documents in `Legacy reports\` and selected Phase A–F folders are retained as evidence, not treated as current instructions.
