# Notebook Structural Refactoring Report

## Scope and source

- **Source notebook:** `D:\term 7\NLP\Final project\Arabic_Misinformation_NLP-authoritative-git-worktree-20261208\Data_and_Speech_Pipeline.ipynb`
- **Source branch/commit:** `input-agent-asr-upgrade` / `edaf122f49c6fe7d93773748ce1771b01f363b0f`
- **Source SHA-256 at inspection:** `a8bd92034eb6baf285fe282356f0dd608c44f438771f0f1428fb65987e1dbc0f`
- **Source structure:** 143 cells (104 Markdown, 39 code).
- The requested filename `Data_and_Speech_Pipeline(1).ipynb` was not present in the checkout; the canonical `Data_and_Speech_Pipeline.ipynb` was used. The source notebook already contained uncommitted edits before this task and was not edited by this refactor.
- **Deliverables:** `Data_and_Speech_Pipeline_Reorganized.ipynb` and `NOTEBOOK_REFACTORING_REPORT.md`. No datasets, split manifests, annotation files, or experiment results were modified.

## New research structure

1. Project Overview and Research Methodology
2. Environment and Configuration
3. Dataset Acquisition
4. Dataset Auditing and Integrity
5. Unified Dataset Construction
6. Evidence Annotation and Validation
7. Arabic Text Preprocessing
8. Exploratory Data Analysis
9. Leakage-Aware Dataset Splitting and Export
10. Arabic Speech Recognition Research
11. Contextual Verification and NLI
12. Input and Data Agent
13. Final Validation and Research Summary

Existing explanatory Markdown, citations, tables, interpretations, and limitations were preserved. Heading levels were normalized beneath the new hierarchy. The four-class verification annotation extension was moved beside the other annotation work, before preprocessing and context analysis, without changing its code or outputs.

## Central configuration and imports

One configuration cell now follows a consolidated imports cell and precedes environment initialization. It contains **103** source-backed settings, with their original values and identifiers retained:

`RANDOM_SEED`, `PROJECT_ROOT`, `DATA_DIR`, `RAW_DIR`, `PROCESSED_DIR`, `ANNOTATIONS_DIR`, `SPLITS_DIR`, `AUDIO_DIR`, `RESULTS_DIR`, `PLOT_STYLE`, `PLOT_FIGURE_SIZE`, `libraries`, `ARAFACTS_DATASET_ID`, `ARAFACTS_RAW_PATH`, `EXPECTED_ARAFACTS_CHECKSUM`, `ARASTANCE_DATASET_ID`, `arastance_files`, `expected_counts`, `expected_columns`, `missing_placeholders`, `arabic_pattern`, `mojibake_pattern`, `encoding_columns`, `encoding_markers`, `presentation_pattern`, `protected_columns`, `allowed_stances`, `pair_columns`, `LABEL_MAPPING`, `ARAFACTS_REPAIRED_PATH`, `STANDARDIZED_PATH`, `QUALITY_REVIEW_PATH`, `ANNOTATION_PILOT_PATH`, `annotation_fields`, `ORIGINAL_BATCH_IDS`, `BATCH_SIZE`, `CONTEXT_REVIEW_PATH`, `arabic_presentation_pattern`, `invisible_formatting_pattern`, `SPLIT_NAMES`, `TARGET_RATIOS`, `EXPORT_DIR`, `METADATA_PATH`, `ASR_MODEL_SIZE`, `ASR_DEVICE`, `ASR_COMPUTE_TYPE`, `ASR_LANGUAGE`, `ASR_SAMPLE_RATE`, `AUDIO_DIRECTORY`, `SUPPORTED_AUDIO_FORMATS`, `ASR_DATASET`, `ASR_CONFIG`, `ASR_SPLIT`, `ASR_SAMPLE_COUNT`, `ASR_DATASET_REVISION`, `FLEURS_PARQUET_URL`, `FLEURS_DIRECTORY`, `MANIFEST_PATH`, `ASR_RESULTS_PATH`, `RUN_ASR_RESEARCH`, `ASR_DEV_COUNT`, `ASR_HELDOUT_COUNT`, `ASR_OPT_SEED`, `ASR_OPT_TOTAL`, `ASR_LOCAL_PARQUET`, `ASR_OPT_DIRECTORY`, `ASR_OPT_MANIFEST`, `ASR_MODEL_CONFIGURATIONS`, `ASR_MODEL_COMPARISON_PATH`, `ASR_TUNING_CONFIGURATIONS`, `ASR_TUNING_RESULTS_PATH`, `ASR_NOISE_CONDITIONS`, `ADAPTIVE_MODELS`, `ASR_ROUTING_POLICIES`, `ADAPTIVE_ASR_RESULTS_PATH`, `FINAL_ASR_CONFIG`, `FINAL_ASR_CONFIG_PATH`, `FINAL_EVALUATION_CONFIGURATIONS`, `FINAL_ASR_RESULTS_PATH`, `CONTEXT_PATH`, `PILOT_PATH`, `EXPANSION_PATH`, `CONTEXT_NLI_MODEL`, `CONTEXT_DEVICE`, `CONTEXT_DTYPE`, `CONTEXT_PATTERNS`, `SCOPE_SENSITIVE_EXPRESSIONS`, `CONTEXT_ENTAILMENT_THRESHOLD`, `VALID_VERIFICATION_LABELS`, `RANKING_EXPRESSIONS`, `CONTEXT_EVAL_SEED`, `CONTEXT_CANDIDATE_COUNT`, `CONTROL_COUNT_PER_CLASS`, `CONTEXT_EVAL_PATH`, `INPUT_AGENT_CONFIG`, `RECOVERY_AUDIO_DIRECTORY`, `RECOVERY_MANIFEST_PATH`, `RECOVERY_SAMPLE_NAMES`, `RECOVERY_CONDITIONS`, `DEPLOYMENT_ASR_CONFIG`, `TEST_ARABIC_CLAIM`, `TEST_NEGATION`, `ASR_AGENT_INTEGRATION_PATH`

Configuration groups cover project paths/reproducibility, dataset acquisition, audit/encoding/quality controls, labels and review, preprocessing, split ratios, CPU/FLEURS ASR, guarded ASR research, context/NLI, and Input Agent/recovery. Runtime objects, datasets, model instances, GPU availability, metrics, and other mutable execution state remain in their workflow cells. The duplicate `pair_columns` setting is defined once because both source declarations had the same value.

All top-level imports were consolidated in the imports cell. Imports local to function bodies or conditional scopes remain local where needed. The source's inline `!pip install ...` was removed from the reorganized notebook; no package installation was performed.

## Oversized code-cell modularization

Safe existing numbered section boundaries were used. Functions and compound statements were not split internally. Research code remains under its existing research execution switch.

| Original cell | New code sections | Lines in resulting sections |
|---:|---:|---|
| 17 | 11 | 12, 18, 59, 21, 20, 15, 20, 20, 45, 78, 24 |
| 25 | 10 | 17, 35, 43, 56, 56, 39, 32, 17, 58, 20 |
| 29 | 11 | 12, 17, 37, 70, 32, 20, 14, 44, 38, 64, 38 |
| 33 | 11 | 19, 27, 44, 34, 35, 87, 26, 50, 20, 47, 23 |
| 37 | 12 | 9, 39, 23, 88, 62, 16, 33, 27, 63, 21, 70, 26 |
| 41 | 10 | 12, 33, 61, 98, 14, 29, 29, 50, 27, 10 |
| 57 | 6 | 9, 202, 205, 12, 9, 31 |
| 61 | 10 | 12, 39, 24, 115, 25, 17, 46, 36, 29, 58 |
| 69 | 8 | 9, 222, 32, 86, 15, 41, 46, 22 |
| 116 | 7 | 15, 59, 115, 79, 51, 42, 28 |
| 77 | 11 | 9, 46, 60, 13, 15, 65, 42, 58, 21, 19, 137 |
| 81 | 14 | 14, 25, 44, 12, 12, 20, 12, 12, 83, 15, 43, 40, 29, 28 |
| 85 | 16 | 23, 39, 108, 33, 144, 56, 53, 275, 71, 59, 140, 62, 18, 43, 100, 41 |
| 89 | 8 | 19, 44, 32, 83, 99, 19, 40, 46 |
| 93 | 12 | 19, 46, 170, 46, 25, 64, 148, 24, 120, 76, 74, 37 |
| 96 | 3 | 22, 15, 482 |
| 120 | 7 | 22, 19, 56, 29, 126, 80, 39 |
| 123 | 8 | 16, 20, 92, 178, 102, 54, 34, 57 |
| 126 | 9 | 16, 26, 47, 205, 47, 44, 64, 27, 27 |
| 129 | 11 | 14, 22, 77, 24, 104, 120, 37, 28, 50, 30, 40 |
| 132 | 13 | 22, 21, 25, 41, 32, 70, 97, 374, 99, 52, 111, 38, 44 |
| 135 | 11 | 25, 57, 52, 30, 56, 102, 187, 93, 26, 48, 42 |
| 138 | 7 | 19, 75, 106, 25, 89, 58, 54 |
| 141 | 8 | 18, 49, 46, 71, 125, 127, 47, 815 |

The original combined outputs of split cells were retained in clearly marked, non-executed historical-output cells. Other existing outputs remain attached to equivalent cells. All saved output objects were verified unchanged and present exactly once. Historical execution counts are stored as metadata; execution counts in the new notebook are cleared so old results are not presented as newly generated.

Some resulting sections remain over 300 lines because their remaining code has no safe existing section boundary; the original function bodies and control-flow blocks were kept intact:

- Resulting section from source cell 020bb03e: 571 lines (kept intact because no further safe section boundary was available).
- Resulting section from source cell 38a82d5c: 306 lines (kept intact because no further safe section boundary was available).
- Resulting section from source cell 96: 482 lines (kept intact because no further safe section boundary was available).
- Resulting section from source cell 87364587: 651 lines (kept intact because no further safe section boundary was available).
- Resulting section from source cell a98ad65c: 658 lines (kept intact because no further safe section boundary was available).
- Resulting section from source cell ee58163d: 702 lines (kept intact because no further safe section boundary was available).
- Resulting section from source cell 46769274: 979 lines (kept intact because no further safe section boundary was available).
- Resulting section from source cell 2ef6e1b9: 887 lines (kept intact because no further safe section boundary was available).
- Resulting section from source cell 132: 374 lines (kept intact because no further safe section boundary was available).
- Resulting section from source cell 141: 815 lines (kept intact because no further safe section boundary was available).

Function definitions and version evolution were preserved. In particular, both top-level `recognize_input_type` definitions and the final public `run_input_agent_v3` remain in their original version order; duplicate inner `transcribe` helpers remain scoped within their factories. No functions were renamed or removed.

## Validation performed

- Notebook JSON parsed successfully.
- All 276 resulting Python code cells parsed successfully with Python's AST parser.
- The 103 configuration names were verified to have one assignment each, in the central configuration cell only.
- Module-level imports were verified to occur only in the consolidated imports cell.
- All 13 major section headings were verified in the requested order.
- Original Markdown bodies were checked for preservation after heading normalization and the annotation-section move.
- Saved outputs were checked for exact content preservation and uniqueness.
- The inline package installer is absent from the new notebook.
- **Not performed:** end-to-end execution, dataset downloads, NLI model loading, ASR benchmarking/optimization, training, or evaluation. No new experimental result is claimed.

## Preservation and limitations

- During structural refactoring, the original source notebook and its pre-existing uncommitted changes were untouched. On 2026-12-09, the owner requested its replacement; the original working-copy bytes (SHA-256 above) were backed up outside this checkout before the old notebook was deleted from Git.
- Existing human-review proposals remain proposals; this refactor does not approve or relabel them.
- Original model settings, output paths, split ratios, seeds, and switches were transferred from the source rather than selected anew.
- Saved notebook outputs remain historical. Rerunning the reorganized notebook from top to bottom requires the same data and model artifacts and has not been certified here.
- Large cohesive functions remain intact when a safe boundary would require splitting a function body; see the table above.

## Files created

- `Data_and_Speech_Pipeline_Reorganized.ipynb`
- `NOTEBOOK_REFACTORING_REPORT.md`

The reorganized notebook is now the sole project notebook in this checkout; current code and setup instructions use its filename. Historical reports and dataset manifests continue to identify the original notebook by its historical name.

## Replacement checks (2026-12-09)

- The removed working-copy source was backed up outside the Git checkout before deletion; its SHA-256 matches the source checksum above.
- The new notebook passes `nbformat.validate`, and all seven read-only Arabic preprocessing probes pass after updating the extractor for the centralized configuration cell.
- Five focused Phase 1 validation unit tests pass. Six independent extension tests pass. The broader Phase 1 suite has one pre-existing `NotebookReviewTests.setUpClass` error: it expects a `haneen-phase1-run` cell ID absent from both the previously tracked notebook and the reorganized notebook. This is not a new experimental or Human Review result.
