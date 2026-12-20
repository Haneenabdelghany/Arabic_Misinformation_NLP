# Notebook cell-by-cell usage guide

## Scope

This guide describes `Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb`. It contains **151 cells**, with 58 code cells and a Markdown explanation immediately above each one. The training subsystem includes a frozen pretrained baseline, the single fine-tuning call, and a best-checkpoint pre/post comparison. The 95-cell `Data_and_Speech_Pipeline_Reorganized.ipynb` remains a separate file.

For inference, run Modules 01–06 and stop before the supporting subsystem. Training and Development selection are enabled when their cells are executed. Protected Test and unrelated optional workflows stay disabled. Do not use Run All. Historical outputs are not proof of a current run.

## Cells, one by one

## Project setup and shared contracts

### 1. `da7e3da7` - Arabic Claim Analysis and Evidence Retrieval System with Speech Input
**Type:** Markdown. Names the project without claiming factual verification. It performs no computation.
### 2. `04abc14a` - Project Overview and Runtime Modules
**Type:** Markdown. Introduces the data-loading, preprocessing and speech/input part of the notebook.
### 3. `52d50806` - Load local verified data and use the six runtime modules in order. Start a fresh kernel at
**Type:** Markdown. Describes the local sources, approved exports, project-root requirement and cells to avoid during protected-data checks. Read before running code; it explicitly warns against Run All.

### 4. `project-architecture-overview` - Project architecture and safe execution
**Type:** Markdown. Summarizes the six-module architecture, safe execution defaults, shared contracts, and separation between runtime components and supporting experiments.
### 5. `explain-6b12eab6` - Load shared imports
**Type:** Markdown. Explains the task of the immediately following code cell: Imports the standard-library utilities, pandas helpers, and notebook display function used by later cells.
### 6. `6b12eab6` - 6b12eab6
**Type:** Code. Imports standard utilities, pandas and `display`; later cells depend on these names. Run before dependent setup cells.
### 7. `mig-md-contracts` - Shared multi-agent contracts
**Type:** Markdown. Explains that common agent contracts are defined inside the notebook rather than imported from project-local implementation modules.
### 8. `explain-mig-shared-contracts` - Define shared data contracts
**Type:** Markdown. Explains the task of the immediately following code cell: Defines the typed partition, source-reference, document, passage, retrieval, and context structures shared by the runtime modules, plus text hashing.
### 9. `mig-shared-contracts` - mig-shared-contracts
**Type:** Code. Defines typed objects for partitions, source references, documents, passages, retrieval results and context findings, plus text hashing and the NLI checkpoint name. Later retrieval and agent cells depend on these types; this cell does not itself run retrieval.

## Module 01 - Data Manager

### 10. `module-01-data-manager` - Module 01 — Data Manager
**Type:** Markdown. Marks the Data Manager: pinned local sources, validation, source linkage, canonical records, task-scoped labels, and existing Arabic preprocessing.
### 11. `explain-mig-project-helpers` - Define project and provenance helpers
**Type:** Markdown. Explains the task of the immediately following code cell: Defines pinned source/split metadata and helpers for hashing files, reading JSONL, validating text, and resolving source records. Listing a Test source is metadata; callers control whether it is read.
### 12. `mig-project-helpers` - mig-project-helpers
**Type:** Code. Defines expected source files and hashes, label-to-relevance mapping, paths and helpers for hashing, reading JSONL and source lookup. The Test filename is listed as metadata; individual callers determine which files are actually opened.
### 13. `explain-mig-dataset-validation` - Define dataset validation checks
**Type:** Markdown. Explains the task of the immediately following code cell: Defines reusable schema, duplicate, preprocessing, label, and cross-partition leakage checks. The cell defines validation; later gated cells decide when to read partitions.
### 14. `mig-dataset-validation` - mig-dataset-validation
**Type:** Code. Defines schema checks, duplicate and leakage checks, preprocessing checks and `run_validation`. Defining it does not perform validation; calling it later can inspect multiple partitions.
### 15. `explain-020bb03e` - Set project paths and safe execution flags
**Type:** Markdown. Explains project configuration, including enabled training and Development selection and disabled protected workflows.
### 16. `020bb03e` - 020bb03e
**Type:** Code. Requires the kernel's current directory to contain the notebook, establishes data/results/audio paths and sets text, ASR and agent configuration. If the root check fails, start the kernel from the project root.

### 17. `4e174c83` - Local sources and approved exports
**Type:** Markdown. Introduces the local dataset loading cells.
### 18. `explain-07b6b414` - Load and verify AraFacts sources
**Type:** Markdown. Explains the task of the immediately following code cell: Checks the pinned fingerprints, loads the original and encoding-repaired AraFacts files, and verifies that the repair preserved claim IDs and order.
### 19. `07b6b414` - 07b6b414
**Type:** Code. Checks raw and encoding-repaired AraFacts fingerprints, loads both CSVs and checks that claim IDs and order match. It does not generate a repaired dataset.
### 20. `explain-a7c79d23` - Load original AraStance Train and Development
**Type:** Markdown. Explains the task of the immediately following code cell: Fingerprint-checks and loads only the original Train and Development CSVs with the expected schema. It does not open AraStance Test.
### 21. `a7c79d23` - a7c79d23
**Type:** Code. Loads and fingerprint-checks only the original AraStance Train and Development CSVs. It does not open the original Test split.
### 22. `original-source-exploration` - Original-source exploration (read-only)
**Type:** Markdown. Explains that the next plots summarize original source labels and missingness without rewriting source data.
### 23. `explain-original-source-exploration-output` - Summarize original source data
**Type:** Markdown. Explains the task of the immediately following code cell: Displays read-only source-label, missingness, source, and text-length summaries from AraFacts and AraStance Train/Development.
### 24. `original-source-exploration-output` - original-source-exploration-output
**Type:** Code. Uses AraFacts and the original AraStance Train/Development frames to display label counts, source distributions, data-quality summaries, and text-length plots. This source-exploration cell does not load the original Test split.
### 25. `7da25dfa` - Conservative Arabic preprocessing
**Type:** Markdown. Explains conservative normalization: preserve original text, normalize presentation forms and whitespace, and retain information such as negation and numbers.
### 26. `explain-29d17911` - Define Arabic and encoding diagnostics
**Type:** Markdown. Explains the task of the immediately following code cell: Defines checks for Arabic letters and suspicious text encoding so malformed content can be detected without rewriting source data.
### 27. `29d17911` - 29d17911
**Type:** Code. Defines checks for Arabic letters and suspicious encoding. Use these helpers before interpreting malformed or non-Arabic text; defining them does not repair files.
### 28. `explain-fd870a67` - Define missing-value detection
**Type:** Markdown. Explains the task of the immediately following code cell: Defines the shared predicate for null and placeholder values used by later cleaning and validation steps.
### 29. `fd870a67` - fd870a67
**Type:** Code. Defines `is_missing_value` for nulls and configured placeholder strings; later cleaning uses it to distinguish empty data from usable text.
### 30. `explain-ba04fbf3` - Define Arabic text preprocessing
**Type:** Markdown. Explains the task of the immediately following code cell: Defines the existing conservative Arabic normalizer for working text, preserving originals and meaning-bearing details such as negation and numbers.
### 31. `ba04fbf3` - ba04fbf3
**Type:** Code. Defines `preprocess_arabic_text`, the reusable normalization used by data and agent components. It returns a working representation instead of rewriting the original source.
### 32. `explain-02ac2d55` - Explore candidate records (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When RUN_CANDIDATE_EXPLORATION is enabled, reads existing candidate JSONL records and prepares cleaned text columns. This is exploratory and may mix partitions; it is disabled by default.
### 33. `02ac2d55` - 02ac2d55
**Type:** Code. Opt-in candidate exploration; `RUN_CANDIDATE_EXPLORATION` defaults to False. Defines a strict JSONL reader, loads existing standardized candidates, and creates cleaned claim/document columns. Candidate records may mix partitions, so keep this disabled when their provenance or scope is not authorized.
### 34. `explain-b553b505` - Define approved split loading and optional validation
**Type:** Markdown. Explains the task of the immediately following code cell: Defines a fingerprint-keyed cache for project split reads. The all-split validation call is guarded because it can inspect protected Test exports; the flag defaults to False.
### 35. `b553b505` - b553b505
**Type:** Code. Defines fingerprint-cached `load_approved_split`. The all-split `run_validation` call is guarded by `RUN_FULL_DATA_VALIDATION=False` because it can inspect protected Test exports.
### 36. `existing-split-exploration` - Existing split sizes, label distributions, and examples
**Type:** Markdown. Describes the split counts, original stance, relevance labels and task-local IDs displayed next, and warns that the overview reads Test exports.
### 37. `explain-existing-split-exploration-output` - Display project split summaries (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When RUN_FULL_DATA_VALIDATION is enabled, summarizes saved split sizes and labels and displays source-linked examples. This all-split view can read Test and is disabled by default.
### 38. `existing-split-exploration-output` - existing-split-exploration-output
**Type:** Code. Displays project split counts and source-linked examples only when `RUN_FULL_DATA_VALIDATION=True`; this optional all-split view reads protected Test exports.
### 39. `e7468925` - Original dataset labels
**Type:** Markdown. Marks the section explaining the dataset-specific label meanings.
### 40. `a69b573f` - Label semantics and scope
**Type:** Markdown. Distinguishes AraFacts labels, AraStance's four stance labels and binary retrieval relevance. Numeric IDs belong to their task namespace and must not be interpreted as global truth labels.
### 41. `explain-9a253897` - Display task-local label mappings
**Type:** Markdown. Explains the task of the immediately following code cell: After optional all-split validation, displays each task namespace, label, and local ID. These integer IDs are not global truth labels.
### 42. `9a253897` - 9a253897
**Type:** Code. Displays task-local label IDs only after optional all-split validation. IDs remain scoped to their task and are not global truth labels.

## Module 02 - Input Agent (Shaza)

### 43. `module-02-input-agent` - Module 02 — Input Agent (Shaza)
**Type:** Markdown. Marks Shaza's Input Agent module, preserving text/audio input, the existing ASR path, and transcript confirmation.
### 44. `cacc2faf` - Speech and Input Agent
**Type:** Markdown. Explains text versus local-audio input, GPU/CPU ASR routing and the confirmation gate. The output is a prepared claim, not a verification verdict.
### 45. `mig-md-speech` - Arabic speech pipeline implementation
**Type:** Markdown. Introduces the in-notebook speech implementation and its public wrapper cells.
### 46. `explain-mig-speech-pipeline` - Define the Arabic speech pipeline
**Type:** Markdown. Explains the task of the immediately following code cell: Defines the existing audio validation, decoding, ASR model hooks, transcription reliability checks, and input-agent helpers. Definitions alone do not initialize or run an ASR model.
### 47. `mig-speech-pipeline` - mig-speech-pipeline
**Type:** Code. Defines `SpeechPipeline`, input configuration, local model loading, audio handling, validation, reliability checks and related helpers. Defining the class is not the same as loading or running an ASR model.
### 48. `explain-e273566c` - Prepare optional GPU ASR support
**Type:** Markdown. Explains the task of the immediately following code cell: Configures CUDA library discovery and GPU availability for the existing ASR path; it does not load or transcribe with a model.
### 49. `e273566c` - e273566c
**Type:** Code. Maintains GPU library handles and exposes `configure_asr_gpu`; it does not itself transcribe audio.
### 50. `explain-a952f79c` - Define lazy speech-model initialization
**Type:** Markdown. Explains the task of the immediately following code cell: Defines explicit initialization and access checks for local ASR models. Model weights load only when the initializer is called.
### 51. `a952f79c` - a952f79c
**Type:** Code. Defines `initialize_speech` and `require_speech_model`, beginning with `asr_model = None`. Model loading occurs when the initializer is called, not simply when the functions are defined; local checkpoints are required.
### 52. `explain-5b954820` - Configure audio decoding
**Type:** Markdown. Explains the task of the immediately following code cell: Constructs the shared SpeechPipeline with the existing preprocessor, model callbacks, and audio settings, then defines the decoding wrapper.
### 53. `5b954820` - 5b954820
**Type:** Code. Constructs `_speech_pipeline` with the existing preprocessor, model callback and audio configuration, and exposes the decoding function. It depends on previous setup and preprocessing cells.
### 54. `explain-f99bb1a5` - Define the transcription wrapper
**Type:** Markdown. Explains the task of the immediately following code cell: Exposes the standard transcription call through the configured speech pipeline; actual transcription requires initialized local model resources and an audio input.
### 55. `f99bb1a5` - f99bb1a5
**Type:** Code. Exposes `transcribe_arabic_audio` by delegating to the configured speech pipeline. Actual transcription requires initialized model resources and an audio input.
### 56. `explain-ab8c7fb3` - Retain the legacy input-type helper
**Type:** Markdown. Explains the task of the immediately following code cell: Defines the legacy path-compatible input-type recognizer for historical callers. The later canonical recognizer is the current public interface.
### 57. `ab8c7fb3` - ab8c7fb3
**Type:** Code. Defines a compatibility wrapper using legacy path handling. Cell 41 later replaces the public function with the current non-legacy version.
### 58. `explain-b20757a6` - Define Arabic claim validation
**Type:** Markdown. Explains the task of the immediately following code cell: Exposes the speech pipeline claim validator to reject unusable Arabic input before downstream processing.
### 59. `b20757a6` - b20757a6
**Type:** Code. Exposes Arabic claim validation through the speech implementation, enabling later agents to reject invalid inputs.
### 60. `explain-d41db457` - Define an ASR attempt with reliability data
**Type:** Markdown. Explains the task of the immediately following code cell: Wraps a transcription attempt with decoding options and returns the transcript together with reliability information.
### 61. `d41db457` - d41db457
**Type:** Code. Exposes a transcription attempt with beam-size and voice-activity-detection options; reliability information is returned by the underlying pipeline.
### 62. `explain-582b00cc` - Define ASR reliability assessment
**Type:** Markdown. Explains the task of the immediately following code cell: Exposes the shared reliability assessment so downstream code can distinguish a usable transcript from an uncertain one.
### 63. `582b00cc` - 582b00cc
**Type:** Code. Exposes the pipeline's reliability assessment for a transcription result. It does not certify the factual correctness of spoken content.
### 64. `explain-a1bf5209` - Define the earlier Input Agent interface
**Type:** Markdown. Explains the task of the immediately following code cell: Retains the original Input Agent wrapper with injectable audio/transcription callbacks; later v2/v3 interfaces add the current confirmation workflow.
### 65. `a1bf5209` - a1bf5209
**Type:** Code. Wraps the original `run_input_agent` interface with configurable decoding and transcription callbacks. The notebook recommends v2/v3 rather than this older interface for audio handoff.
### 66. `explain-294cca73` - Define canonical input-type recognition
**Type:** Markdown. Explains the task of the immediately following code cell: Routes supported text/audio input to the existing recognizer and supported audio-format list without the legacy path behavior.
### 67. `294cca73` - 294cca73
**Type:** Code. Defines the public `recognize_input_type` without legacy path handling. Cell `ab8c7fb3` keeps the legacy recognizer under a separate name.
### 68. `explain-5f20ac14` - Define Input Agent v2 confirmation gate
**Type:** Markdown. Explains the task of the immediately following code cell: Adds the confirmation step for spoken claims before allowing their transcript to proceed to downstream agents.
### 69. `5f20ac14` - 5f20ac14
**Type:** Code. Exposes `run_input_agent_v2`, adding the audio-confirmation gate before a spoken claim proceeds downstream.
### 70. `explain-eb7baef4` - Define transcript confirmation and correction
**Type:** Markdown. Explains the task of the immediately following code cell: Accepts a pending audio handoff and a user-confirmed or corrected transcript, completing the human confirmation workflow.
### 71. `eb7baef4` - eb7baef4
**Type:** Code. Exposes `confirm_audio_claim`, which accepts an awaiting-confirmation message and a confirmed or corrected transcript. It is required to complete the audio confirmation workflow.
### 72. `explain-5e30a67b` - Define lazy deployment-GPU management
**Type:** Markdown. Explains the task of the immediately following code cell: Defines explicit load and release helpers for the deployment GPU ASR model to avoid loading or retaining it unnecessarily.
### 73. `5e30a67b` - 5e30a67b
**Type:** Code. Resets the pipeline's deployment GPU-model reference and defines load/release helpers. Calling the loader requires the corresponding local model and supported GPU environment.
### 74. `explain-a5a6cefa` - Define GPU transcription
**Type:** Markdown. Explains the task of the immediately following code cell: Wraps transcription with the deployment GPU model and requested waveform/decoding options; it does not independently initialize the model.
### 75. `a5a6cefa` - a5a6cefa
**Type:** Code. Exposes GPU transcription with the chosen model, waveform and decoding options. It does not initialize the model by itself.
### 76. `explain-b1914d8d` - Define hardware-aware transcription
**Type:** Markdown. Explains the task of the immediately following code cell: Selects the deployment GPU path or CPU fallback based on configuration and availability, with an explicit CPU-only option.
### 77. `b1914d8d` - b1914d8d
**Type:** Code. Builds a transcriber that chooses the deployment GPU route or CPU fallback based on configuration and availability. `force_cpu` can request CPU behavior.
### 78. `explain-b4fccad7` - Define the current Input Agent v3
**Type:** Markdown. Explains the task of the immediately following code cell: Exposes the current public text/audio input interface, including optional CPU forcing and injectable transcription functions; spoken input still requires confirmation.
### 79. `b4fccad7` - b4fccad7
**Type:** Code. Exposes the final public `run_input_agent_v3` interface for text or audio, optional CPU forcing, and injectable audio/transcription functions. Audio remains subject to confirmation.
### 80. `mig-md-shaza` - Shaza Input Agent boundary
**Type:** Markdown. Introduces the class wrapper for the existing versioned Input Agent handoff.
### 81. `explain-mig-shaza-input-agent` - Define Shaza input boundary
**Type:** Markdown. Explains the task of the immediately following code cell: Wraps the established speech/input pipeline as ShazaInputAgent and returns its structured handoff without producing a factual verdict.
### 82. `mig-shaza-input-agent` - mig-shaza-input-agent
**Type:** Code. Wraps the deployed v3 route over the shared speech pipeline and returns its structured handoff; it does not decide claim truth.
### 83. `explain-8763cf96` - Inventory local FLEURS audio
**Type:** Markdown. Explains the task of the immediately following code cell: Reads the local FLEURS manifest and counts available supported recordings. This is an inventory, not fresh ASR inference or a benchmark.
### 84. `8763cf96` - 8763cf96
**Type:** Code. Reads the FLEURS audio manifest and counts available supported local audio files. It is an inventory display, not an ASR evaluation or new transcription.

## Module 03 - Evidence Retrieval (Jana)

### 85. `module-03-evidence-retrieval` - Module 03 — Evidence Retrieval (Jana)
**Type:** Markdown. Marks Jana's local partition-aware evidence retrieval module and its ranked, source-linked query interface.
### 86. `260061ec` - Partition-local passage retrieval
**Type:** Markdown. Introduces evidence retrieval and verification.
### 87. `phase-a-evidence-guide` - Partition-local evidence and separate decisions
**Type:** Markdown. Describes the local corpus, `build_evidence_corpus`, `retrieve_evidence`, word/character TF-IDF ranking and source provenance. A high lexical score is relevance evidence, not factual confidence.
### 88. `explain-phase-a-evidence-api` - Define local evidence retrieval
**Type:** Markdown. Explains the task of the immediately following code cell: Implements the documented source-linked corpus and query API: builds partition-scoped documents/passages, ranks them with word/character TF-IDF, and returns ranked results with provenance.
### 89. `phase-a-evidence-api` - phase-a-evidence-api
**Type:** Code. Defines passage segmentation, corpus fingerprinting, and ranked retrieval with reusable fitted indexes. The runtime builder excludes upstream Test sources and retains original spans and hashes for eligible records. The gated retrieval evaluator explicitly uses the full historical corpus protocol.

## Module 04 - Analysis Engine (Haneen)

### 90. `module-04-analysis-engine` - Module 04 — Analysis Engine (Haneen)
**Type:** Markdown. Marks Haneen's analysis module and distinguishes stance/NLI relation signals from factual verification and context integrity.
### 91. `explain-haneen-stance-handoff` - Define Haneen analysis and checkpoint loading
**Type:** Markdown. Explains the task of the immediately following code cell: Defines the lazy deployment-manifest validator, checkpoint hash/split/label checks, local stance and frozen-NLI model loading/cache, and Haneen analysis. AraStance and NLI outputs are relation signals, not factual truth or context-integrity labels.
### 92. `haneen-stance-handoff` - haneen-stance-handoff
**Type:** Code. Validates the explicit deployment pointer, artifact hashes, completed run history, split identity, label order, and pinned model metadata before loading. Reuses the stance and frozen NLI models while pointer bytes and artifact metadata are unchanged. Stance and NLI are relation signals, not factual truth or context-integrity judgments.

## Module 05 - Orchestrator

### 93. `module-05-orchestrator` - Module 05 — Orchestrator
**Type:** Markdown. Marks the Orchestrator that connects input, retrieval, and analysis without merging their semantics.
### 94. `explain-runtime-orchestrator` - Define the end-to-end orchestrator
**Type:** Markdown. Explains the Shaza-to-Jana-to-Haneen workflow and how to resume a pending audio claim after confirmation.
### 95. `runtime-orchestrator` - runtime-orchestrator
**Type:** Code. Defines `run_notebook_verification` and `resume_notebook_verification`: validates ready input, retrieves evidence, and passes it to Haneen. Resume uses the confirmed transcript without rerunning ASR.
### 96. `integration-runtime-verification` - Integration and Runtime Verification
**Type:** Markdown. Documents the fixture-based integration verification path and its safe opt-in boundary.
### 97. `explain-haneen-stance-live-demo` - Run the fixture integration demo (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When RUN_RUNTIME_DEMO is enabled, tests the pipeline using an in-notebook fixture, checks abstention/context boundaries, and exercises local frozen-model inference. It is disabled by default and does not use dataset examples.
### 98. `haneen-stance-live-demo` - haneen-stance-live-demo
**Type:** Code. Runs the Haneen demo only when `RUN_RUNTIME_DEMO=True`; it depends on an explicitly validated deployment and does not run by default.

## Module 06 - Reporting and Evaluation

### 99. `module-06-reporting-evaluation` - Module 06 — Reporting and Evaluation
**Type:** Markdown. Marks the reporting and evaluation module, keeping evaluation outputs distinct from runtime verdicts.
### 100. `mig-md-eval` - Retrieval evaluation implementation
**Type:** Markdown. Introduces judged-pool metrics used in the later evaluation section.
### 101. `explain-mig-retrieval-evaluation` - Define judged-pool retrieval metrics
**Type:** Markdown. Explains the task of the immediately following code cell: Defines judged-pool construction and Recall@k, MRR, nDCG, and per-query evaluation. Unjudged results are not silently treated as irrelevant.
### 102. `mig-retrieval-evaluation` - mig-retrieval-evaluation
**Type:** Code. Defines judged pools and calculations including Recall@5/10, MRR and nDCG@10. Unjudged results are not automatically treated as irrelevant.
### 103. `validation-retrieval-protocol` - Retrieval evaluation (opt-in)
**Type:** Markdown. Explains the project-Validation corpus, judged pools, fingerprinting and measurement limits. **Although indexed records are project Validation, original Train, Development and Test CSVs are read for provenance linkage; skip if original Test is protected.**
### 104. `explain-validation-retrieval-corpus` - Build the validation retrieval corpus (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When RUN_RETRIEVAL_EVALUATION is enabled, builds and checks the Validation corpus and judged pools. Its provenance audit can inspect upstream Test; it is disabled by default.
### 105. `validation-retrieval-corpus` - validation-retrieval-corpus
**Type:** Code. Enabled by `RUN_RETRIEVAL_EVALUATION`. Builds the corpus, checks provenance and partition consistency, loads the Validation relevance export, constructs judged pools, and displays corpus statistics. Its provenance checks can read original Test sources, as described in `validation-retrieval-protocol`.
### 106. `validation-retrieval-sampling` - Diagnostic query sample (opt-in)
**Type:** Markdown. Explains deterministic selection of representative claims by lexical-overlap bands, multiple positives and a possible no-judged-positive case. These examples are diagnostic, not a benchmark by themselves.
### 107. `explain-validation-retrieval-examples` - Display diagnostic retrieval examples (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When retrieval evaluation is enabled, selects diagnostic Validation queries, retrieves ranked passages, and displays source provenance. These examples are not factual verdicts or a standalone benchmark.
### 108. `validation-retrieval-examples` - validation-retrieval-examples
**Type:** Code. Enabled by `RUN_RETRIEVAL_EVALUATION`. Uses the corpus and judged pools from `validation-retrieval-corpus` to select examples, run ranked queries, and show passages and linked sources. It does not establish factual truth.
### 109. `55420099` - Evaluation protocols
**Type:** Markdown. Marks the beginning of retrieval, speech and model evaluation material.
### 110. `1aaf2703` - Evaluation protocols and limits
**Type:** Markdown. Summarizes retrieval metric interpretation, the distinction between text relation and fact checking, and limits of saved speech evaluation. Advises against tuning on Test.
### 111. `validation-retrieval-metrics-guide` - Phase 1: Validation judged-pool metrics and error analysis
**Type:** Markdown. Explains the judged-pool retrieval metrics, exclusions, per-query interpretation, and limits of the retrieval evaluation.
### 112. `explain-validation-retrieval-metrics` - Evaluate judged-pool retrieval (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When retrieval evaluation is enabled, computes and displays the saved Validation retrieval metrics and error-analysis tables; this does not establish factual truth.
### 113. `validation-retrieval-metrics` - validation-retrieval-metrics
**Type:** Code. Calculates and displays the saved validation retrieval metrics only when the retrieval-evaluation switch is enabled; it does not establish factual truth.
### 114. `explain-fa286d8a` - Check the shared transcript edit-distance helper
**Type:** Markdown. Explains the task of the immediately following code cell: Provides the speech pipeline edit-distance helper for comparing a predicted transcript with a reference.
### 115. `fa286d8a` - fa286d8a
**Type:** Code. Exposes the speech pipeline's edit-distance helper for transcript evaluation.
### 116. `explain-731e5541` - Define ASR evaluation normalization
**Type:** Markdown. Explains the task of the immediately following code cell: Normalizes transcript/reference text consistently before word- and character-error calculations.
### 117. `731e5541` - 731e5541
**Type:** Code. Exposes the text normalization used before comparing speech transcripts and references.
### 118. `explain-eeeabfa0` - Define and sanity-check WER helpers
**Type:** Markdown. Explains the task of the immediately following code cell: Defines word normalization, edit distance, and recovery WER calculation, then checks simple exact-match and empty-prediction cases; it is not a fresh ASR benchmark.
### 119. `eeeabfa0` - eeeabfa0
**Type:** Code. Defines word normalization, edit-distance and recovery WER helpers, then checks simple exact/empty-prediction cases. This is metric logic, not an actual ASR benchmark.
### 120. `explain-e14e2885` - Display saved held-out ASR results (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When RUN_HELDOUT_ASR_REPORT is enabled, reads the existing evaluation JSON and reports its recorded WER/CER/speed values. It does not rerun inference and is disabled by default.
### 121. `e14e2885` - e14e2885
**Type:** Code. Opt-in execution: the relevant `RUN_*` flag defaults to False. Reads a historical held-out evaluation JSON, selects the recorded Large-v3 GPU clean configuration and displays WER, CER and speed. It does not rerun inference; skip protected held-out-result reads when required.
### 122. `saved-asr-examples` - Saved ASR transcripts (historical output; no inference)
**Type:** Markdown. Explains that the following examples come from a saved FLEURS result file and no audio or model is loaded.
### 123. `explain-saved-asr-examples-output` - Display historical ASR examples (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When the held-out ASR report flag is enabled, shows saved sample statuses, metadata, and transcript/reference excerpts. It reads recorded results rather than transcribing audio.
### 124. `saved-asr-examples-output` - saved-asr-examples-output
**Type:** Code. Opt-in execution: the relevant `RUN_*` flag defaults to False. Displays saved sample status counts, metadata, and selected transcript/reference excerpts. It reads historical evaluation data; it does not perform fresh transcription.

## Supporting subsystem - training and checkpoints

### 125. `supporting-model-training` - Supporting Subsystem — Model Training and Checkpoint Management
**Type:** Markdown. Introduces the separate Haneen training and checkpoint-management subsystem.
### 126. `explain-stance-deployment-publication` - Define checkpoint deployment publication
**Type:** Markdown. Explains validation before updating the runtime deployment pointer.
### 127. `stance-deployment-publication` - Publish a validated run
**Type:** Code. Defines the writer for per-run records and the active deployment pointer. Does not publish anything by itself.
### 128. `haneen-full-data-phase2-guide` - Approved AraStance experiment
**Type:** Markdown. Documents the full-data Train/Development boundary and the standard run. Any references to weighted or scheduled variants are historical; those run cells are disabled and are not active alternatives.
### 129. `explain-haneen-stance-prepare` - Prepare the approved stance-training data (optional)
**Type:** Markdown. Explains the enabled training preparation: load Train/Development only, preserve the original stance labels, and prepare records with overlap checks.
### 130. `haneen-stance-prepare` - haneen-stance-prepare
**Type:** Code. When `RUN_APPROVED_TRAINING=True`, loads approved original AraStance Train/Development data, applies existing preprocessing, and prepares the original four-way stance task. Otherwise it skips without loading training data.
### 131. `explain-haneen-full-data-audit` - Audit full Train and Development isolation (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When approved training is enabled, checks complete Train coverage, source IDs, duplicates/group leakage, class distribution, and split isolation, then records a run manifest. It does not train a model.
### 132. `haneen-full-data-audit` - haneen-full-data-audit
**Type:** Code. When approved training is enabled, verifies full Train coverage, source IDs, split separation, duplicate/group isolation, label distribution, and writes a new run manifest. It does not train a model.
### 133. `explain-haneen-full-data-tokenization` - Load local tokenizer and encode records (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: When approved training is enabled, loads the pinned local tokenizer/config, checks label order and sequence limits, encodes Train/Development, and saves run configuration; it does not train.
### 134. `haneen-full-data-tokenization` - haneen-full-data-tokenization
**Type:** Code. When approved training is enabled, loads the pinned local tokenizer/config, checks label semantics and sequence lengths, encodes Train and eligible Development data, and records the run configuration; it does not call training.
### 135. `explain-haneen-full-data-trainer` - Define full-data training and evaluation
**Type:** Markdown. Explains the task of the immediately following code cell: Defines batching, stance metrics, training/evaluation loop, early stopping, best-checkpoint persistence, and epoch-history output. Definitions do not start a run.
### 136. `haneen-full-data-trainer` - haneen-full-data-trainer
**Type:** Code. Defines full-data training/evaluation, per-prediction stance scores, and the explicit parameter-freezing audit. Training requires a matching completed frozen baseline; the saved training configuration links its hash. Definitions do not start training.
### 137. `explain-haneen-full-data-baseline-tools` - Define the common baseline comparison protocol
**Type:** Markdown. Explains the fair pre/post comparison and why it cannot guarantee improvement or isolate unfreezing from head-only training.
### 138. `haneen-full-data-baseline-tools` - Define baseline and comparison helpers
**Type:** Code. Defines frozen inference, exact data/tokenizer/encoding fingerprints, matched warmup/timing, protocol validation, and reload-based comparison/report persistence. Definitions do not execute models.
### 139. `explain-haneen-full-data-baseline` - Stage A: frozen pretrained Transformer baseline
**Type:** Markdown. Explains running the existing pinned pretrained model with every parameter frozen before the optimizer is used.
### 140. `haneen-full-data-baseline` - Execute the frozen pretrained baseline (optional)
**Type:** Code. With approved setup enabled, runs inference on eligible Development and saves predictions, scores, metrics, confusion matrix, timing, protocol, and zero trainable parameters under `pretrained_baseline/evaluation.json`. Refuses overwrite; no optimizer or Test data.
### 141. `explain-haneen-full-data-run-standard-history` - Saved training output provenance
**Type:** Markdown. Identifies the saved training output as interrupted and distinguishes it from the completed deployment.
### 142. `explain-haneen-full-data-run-standard` - Stage B: fine-tune the final encoder block and existing head
**Type:** Markdown. Explains the required baseline, preserved full-Train configuration, trainable-parameter audit, frozen earlier encoder layers, and Development-only checkpoint selection.
### 143. `haneen-full-data-run-standard` - haneen-full-data-run-standard
**Type:** Code. Contains the notebook's only executable `full_data_run_experiment` call. It requires the Stage A baseline and trains the standard final-block/pooler/head configuration.
### 144. `explain-haneen-full-data-select-and-plot` - Evaluate and publish the completed standard checkpoint
**Type:** Markdown. Explains why only a completed run can be evaluated and published. The deployment record is validated before updating the active pointer.
### 145. `haneen-full-data-select-and-plot` - haneen-full-data-select-and-plot
**Type:** Code. When `RUN_APPROVED_SELECTION=True` and the approved training setup exists in the same kernel, loads only the standard run, evaluates eligible Development, checks the selected best epoch, and produces its curves, class report, and confusion matrix.
### 146. `explain-haneen-full-data-pre-post-comparison` - Stage C: measured pre/post comparison
**Type:** Markdown. Explains reloading the best checkpoint, checking identical evaluation inputs, and reporting honest class-level gains or deterioration without using Test.
### 147. `haneen-full-data-pre-post-comparison` - Compare the frozen baseline with the best checkpoint (optional)
**Type:** Code. With selection enabled after training, reloads the best model, verifies the baseline/training link and selected Macro F1, and saves the measured pre/post table, predictions/scores, class metrics/confusion matrices, timing, and accuracy gap in `baseline_vs_finetuned`. Development is not untouched evaluation.
### 148. `haneen-full-data-interpretation-boundary` - All outputs describe AraStance stance classification only. Agree/Disagree/Discuss/Unrelate
**Type:** Markdown. Reiterates that stance labels are not factual truth, and that NLI, evidence sufficiency, context, input, and retrieval are separate responsibilities.
### 149. `haneen-full-data-finalization-guide` - Final comparison and Test boundary
**Type:** Markdown. States that selection is frozen before the following comparison and final Test stage. The following code cell is not routine validation.
### 150. `explain-haneen-full-data-comparison-and-test` - Run final comparison/Test evaluation (optional)
**Type:** Markdown. Explains the task of the immediately following code cell: Only after selection is frozen and RUN_FINAL_TEST_EVALUATION is explicitly enabled, evaluates the held-out comparison/Test data. It is not for training, tuning, or checkpoint selection.
### 151. `haneen-full-data-comparison-and-test` - haneen-full-data-comparison-and-test
**Type:** Code. Runs only with `RUN_FINAL_TEST_EVALUATION=True` after selection is frozen. It is a deliberate finalization path, not training, tuning, routine validation, or a default notebook step.

## Historical guide entries for cells no longer in this notebook

The following descriptions are retained for historical reference only. These
cells and their embedded outputs are not present in the current 151-cell notebook.

#### `historical-experiment-archive` - Historical experiments (preserved, disabled)
**Type:** Markdown. Explains that earlier Haneen experiments remain preserved for provenance but are disabled as active execution paths.
#### `explain-haneen-stance-handoff-legacy-archive` - Preserve the previous Haneen handoff source
**Type:** Markdown. Explains the task of the immediately following code cell: This cell contains the superseded handoff code as comments with its saved output preserved; it is non-executable and not the current runtime.
#### `haneen-stance-handoff-legacy-archive` - haneen-stance-handoff-legacy-archive
**Type:** Code. Preserves the superseded source and saved output for the earlier Haneen handoff/demo; the commented source is non-executable and is not the active workflow.
#### `explain-haneen-stance-live-demo-legacy-archive` - Preserve the previous Haneen demo source
**Type:** Markdown. Explains the task of the immediately following code cell: This cell contains the superseded demo code as comments with its saved output preserved; it is non-executable and not the current runtime.
#### `haneen-stance-live-demo-legacy-archive` - haneen-stance-live-demo-legacy-archive
**Type:** Code. Preserves the superseded source and saved output for the earlier Haneen handoff/demo; the commented source is non-executable and is not the active workflow.
#### `preserved-historical-protocol-notes` - Preserved historical protocol notes
**Type:** Markdown. Retains superseded protocol notes for historical context; these are not current execution instructions.
#### `haneen-stance-protocol` - AraStance stance and model boundaries
**Type:** Markdown. Preserves the protocol for the historical pretrained-versus-fine-tuned stance experiment and its data boundaries. It is not the active full-data training workflow.
#### `explain-haneen-stance-baseline` - Archive the historical pretrained baseline
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the earlier small-sample baseline inference code and output as comments for traceability. It cannot run as a training path.
#### `haneen-stance-baseline` - haneen-stance-baseline
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-haneen-stance-train` - Archive the historical small-sample training run
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the earlier 256-row experiment source and output as comments; it is disabled and does not train.
#### `haneen-stance-train` - haneen-stance-train
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-haneen-stance-comparison` - Archive the historical small-sample comparison
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the prior comparison code/output as comments; it is not part of the active evaluation workflow.
#### `haneen-stance-comparison` - haneen-stance-comparison
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `haneen-stance-handoff-guide` - Historical bounded-run interpretation (archived)
**Type:** Markdown. Interprets an earlier 53-example comparison and explains the Shaza → retrieval → Haneen → Orchestrator flow. Treat its numbers as historical; do not assume they describe the current full-data run.
#### `haneen-stance-extended-protocol` - Historical extended experiment (archived)
**Type:** Markdown. Explains the separate 15-epoch maximum, patience-3 historical experiment and its Train/selection/comparison boundaries. This is distinct from the full-data training run.
#### `explain-haneen-stance-extended-train` - Archive the historical extended training run
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the old extended small-sample training code/output as comments; this cell is disabled.
#### `haneen-stance-extended-train` - haneen-stance-extended-train
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-haneen-stance-extended-evaluation` - Archive the historical extended evaluation
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the old extended-run Development evaluation as comments/output; it does not evaluate a checkpoint when executed.
#### `haneen-stance-extended-evaluation` - haneen-stance-extended-evaluation
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-haneen-stance-extended-comparison` - Archive the historical extended comparison
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the old comparison results as comments/output; it is not a current model-selection path.
#### `haneen-stance-extended-comparison` - haneen-stance-extended-comparison
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-haneen-full-data-run-weighted` - Archive the weighted alternative run
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the historical weighted-loss invocation as comments/output. It is deliberately disabled; only the standard run is active.
#### `haneen-full-data-run-weighted` - haneen-full-data-run-weighted
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-haneen-full-data-run-scheduled` - Archive the scheduled alternative run
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the historical scheduled/gradient-clipped invocation as comments/output. It is deliberately disabled; only the standard run is active.
#### `haneen-full-data-run-scheduled` - haneen-full-data-run-scheduled
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `0e37abc0` - Historical direct-classifier campaign (archived)
**Type:** Markdown. Introduces the archived direct four-class classifier campaign, which compared variants against NLI-prompt references. It is separate from the active `haneen-full-data-run-standard` workflow.
#### `explain-1bbc88fc` - Archive the direct-classifier campaign setup
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the historical two-arm campaign preparation and provenance checks as comments/output. It cannot create or run a campaign.
#### `1bbc88fc` - 1bbc88fc
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-b0f87935` - Archive historical campaign baselines
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves pretrained/campaign baseline evaluation code as comments/output; it is non-executable.
#### `b0f87935` - b0f87935
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-ed8be2cc` - Archive historical campaign training
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the historical two-arm training invocation as comments/output. It is non-executable and is not an alternative active trainer.
#### `ed8be2cc` - ed8be2cc
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-03f3742a` - Archive historical campaign selection
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the campaign selection/reporting code as comments/output; it is not run and does not select a checkpoint.
#### `03f3742a` - 03f3742a
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.
#### `explain-9ddef48b` - Archive historical campaign comparison
**Type:** Markdown. Explains the task of the immediately following code cell: Preserves the campaign comparison code/output as comments; it is non-executable and is not a current evaluation step.
#### `9ddef48b` - 9ddef48b
**Type:** Code. The original code is commented out and cannot execute; the saved cell output and corresponding historical experiment artifacts are retained.

## Workflow summary

1. Configure the workspace and read the module/task explanation before running its code.
2. Follow the Data Manager, Input Agent, Evidence Retrieval, Analysis Engine, and Orchestrator boundaries in order.
3. Keep training, checkpoint selection, evaluation, and Test finalization disabled unless the corresponding approved workflow is explicitly intended.
4. Historical experiment cells are preserved for provenance; they do not form additional active training paths.
