# Arabic Claim Analysis and Evidence Retrieval System with Speech Input

Open the [current annotated notebook](Arabic_Misinformation_Agentic_Pipeline.ipynb).
It has 193 cells, including a Markdown explanation immediately above each code
cell. The original 95-cell notebook is a separate file.

The notebook includes **Module 07 — Agentic AI Integration**: an Autonomous
Supervisor that searches the internal corpus first, escalates to real online
web search (free providers, no API key) only when internal evidence is
inadequate, retries/replans after failures, and abstains automatically. The
runtime has no human-review or confirmation step.

The notebook preserves four logical agents: Shaza (input and speech), Jana (evidence
retrieval), Haneen (claim-evidence analysis), and the Orchestrator
(structured handoffs, retrieval failures and an abstaining final report).
This is research code, not independently validated factual verification.

## Notebook workflow

1. **Data and speech:** local source checks, original-label exploration,
   unchanged Arabic preprocessing, ASR and the autonomous Input Agent
   (automatic reliability checks, recovery and abstention; no confirmation).
2. **Original labels and scope:** AraFacts source labels and metadata;
   AraStance Agree, Disagree, Discuss and Unrelated. Existing binary relevance
   assignments support retrieval evaluation, not factual classification.
3. **Jana:** partition-linked word/character TF-IDF hybrid retrieval,
   exact passages, source identification and judged-pool evaluation.
   Optional BM25 (Arabic light10), dense multilingual-E5 and rank-fusion
   rankers share the same passages and provenance; a Validation-only
   comparison decides whether to switch from TF-IDF (default unchanged).
4. **Evaluation and Haneen:** saved ASR/retrieval results, a single
   frozen pretrained baseline followed by the full-data stance training run
   and best-checkpoint pre/post comparison, plus an opt-in multi-agent demonstration.
   Earlier experiment artifacts remain separate from the current notebook.

See [notebook structure](NOTEBOOK_STRUCTURE.md),
[research workflows](docs/research_workflows.md), and
[ASR configuration](ASR_CONFIGURATION.md) for execution boundaries.
For inference, execute Modules 01–07 and stop before the supporting subsystem:
select the first code cell of the supporting subsystem
(`write_stance_deployment_record`) and use **Execute Above Cells**.
The agentic entry point is `run_agentic_verification(user_input, corpus)`.
Build a Validation corpus once and reuse it across requests; its runtime mode
excludes upstream Test sources. Do not use Run All: `RUN_APPROVED_TRAINING` and
`RUN_APPROVED_SELECTION` are on, so Run All starts a new training run (about
1.5 hours on an 8 GB GPU) in a new timestamped results folder.
Saved outputs come from the completed 2026-12-18 runs summarized below.

Haneen reports learned stance and frozen NLI entailment/contradiction/neutral
relations separately, with evidence passages, uncalibrated scores, uncertainty,
and abstention. NLI is not factual truth.
Context comparison is not currently implemented; context stays unverified. It creates no
supervised class. ARAFA and project-wide generated factual labels are excluded.
The current notebook does not implement human/manual annotation or automated
claim review; the existing repository's separate review materials are retained.

## Latest results (2026-12-18)

All numbers below are on the Development/Validation split. The protected Test
split was not used for training, model selection or any of these measurements.

### Haneen stance model (AraStance four-way stance)

Base model `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (pinned revision
`8adb042d`). Only the last encoder layer, the pooler and the classifier were
trained (7.7M of 279M parameters), with standard cross-entropy, learning rate
3e-5, batch size 16, maximum input length 256 tokens, 20 epochs (88 minutes,
bf16, 3.2 GB peak GPU memory). Training used 2,848 rows; the checkpoint was
selected by macro-F1 on 111 eligible Development rows (best epoch 18).

| Measurement | Frozen baseline | Fine-tuned | Change |
|---|---|---|---|
| Accuracy | 31.53% | **71.17%** | +39.64 |
| Macro precision | 31.05% | 69.87% | +38.82 |
| Macro recall | 32.64% | 63.35% | +30.71 |
| Macro F1 | 28.50% | **60.89%** | +32.39 |

| Class | Precision | Recall | F1 | Development rows |
|---|---|---|---|---|
| Agree | 0.737 | 0.903 | 0.812 | 31 |
| Disagree | 0.688 | 0.647 | 0.667 | 17 |
| Discuss | 0.667 | 0.100 | 0.174 | 20 |
| Unrelated | 0.704 | 0.884 | 0.784 | 43 |

Discuss is the weak class (2 of 20 found). Most articles are longer than the
256-token limit (median about 690 tokens in Train and 830 in Development), so
much of each article is cut off.
With only 111 Development rows, one row is worth about 0.9 accuracy points.

Results are in `results/haneen_arastance_full_data_20261218T141130608574Z/`:
reports, epoch history, `learning_curves.png`, `per_class_metrics.png`,
`confusion_matrix.png` and `baseline_vs_finetuned/`. The active model is recorded
in `results/haneen_stance_deployment.json`. **The model weights
(`standard_cross_entropy/best_checkpoint/model.safetensors`, 1.1 GB) are not in
Git** because GitHub rejects files over 100 MB. Copy that `best_checkpoint/`
folder from a teammate into the same path before running the live or runtime
demos; without it, those cells fail.

### Retrieval and agentic runtime (Validation only)

| Check | Result |
|---|---|
| Internal retrieval (TF-IDF, 36 claims with a judged relevant article) | Recall@10 0.965, MRR 0.828, nDCG@10 0.871 |
| Method comparison (33 claims) | MRR: TF-IDF 0.851, BM25 0.810, TF-IDF+BM25 fusion 0.861, dense E5 0.896, fusion with E5 0.876. No method is significantly better than TF-IDF (paired bootstrap 95% CI), so TF-IDF stays the default. |
| Escalation threshold (76 claims) | The default `internal_min_lexical_score = 0.20` was best of 0.10–0.30: 84.2% correct internal-vs-online decisions. Optimistic, because each Validation claim's own articles are in the corpus. |
| Mocked agentic scenarios | 39 passed, 0 failed; all Supervisor metrics 1.0 on 16 designed scenarios |
| Real online integration test | Passed (ddgs news and Arabic Wikipedia returned results; provenance checks passed) |
| Live demonstration | Found adequate internal evidence and stayed internal; `factual_verdict = NOT_ISSUED` by design |

The comparison and escalation cells skip 29 Validation relevance judgments whose
articles came from AraStance Test, because the runtime corpus leaves those
articles out; the cells print how many were skipped.

### Optional cells

These flags are on, so their cells recompute and show results when run:
`RUN_RETRIEVAL_EVALUATION`, `RUN_RETRIEVAL_COMPARISON` (downloads
`intfloat/multilingual-e5-base`, about 1.1 GB, on first run),
`RUN_ESCALATION_EVALUATION`, `RUN_AGENTIC_LIVE_DEMO` and
`RUN_ONLINE_INTEGRATION_TEST` (both use the live web), `RUN_RUNTIME_DEMO` and
`RUN_HELDOUT_ASR_REPORT`. After changing a flag, run the cell that defines it
before running the result cell.

These stay off: `RUN_FULL_DATA_VALIDATION` (reads protected Test exports),
`RUN_CANDIDATE_EXPLORATION` (needs the private, Git-ignored
`data/processed/standardized_candidates.jsonl`) and `RUN_FINAL_TEST_EVALUATION`
(the one-time Test evaluation).

The Git-ignored `data/processed/canonical_record_index.jsonl` used for these runs
is a replacement copy whose fingerprint was accepted in the handoff manifest; see
[the canonical index change note](data/processed/metadata/CANONICAL_INDEX_CHANGE.md).

## Supporting infrastructure

The notebook contains its speech, input-agent, retrieval, evaluation, contracts
and validation implementations; it does not import project-local modules.
`haneen_recover_arafacts.py` remains an independent provenance utility using
`haneen_phase1_extension.py` and `haneen_phase1_validation.py`, not a setup step.
The former `shaza_input_agent.py` and `haneen_retrieval_evaluation.py` supplied
historical module implementations; their active equivalents are in the notebook.

## Environment and validation

`requirements.txt` records the Windows/Python 3.12 environment, including the
web-search (`ddgs`) and page-extraction (`trafilatura`) packages used by Module 07;
`requirements-gpu-windows.txt` is only a GPU supplement. The 2026-12-18 runs
used Python 3.12.14, `torch` 2.15.0+cu132 and an NVIDIA RTX 5050 Laptop GPU
(8 GB).
See the [dependency compatibility report](reports/python312_dependency_compatibility_report.md).
Do not replace an existing environment just to run cleanup checks.

From the project directory, `python -B -m unittest discover -s tests -q`
runs the retained focused suite. `-B` avoids bytecode writes, `discover`
finds tests under `tests`, and `-q` suppresses per-test output.
`run_validation(save=False)` checks local sources, retained exports,
preprocessing and exact/normalized split overlap without saving reports.
These checks do not train models or establish Arabic ASR/factual accuracy.

## Data, privacy and licenses

Original raw/recovered AraFacts and AraStance files, encoding-repaired
AraFacts copies, source metadata, existing relevance split assignments,
audio fixtures and historical retrieval outputs remain. Stance model weights
are not stored in Git.
Mixed derived exports no longer contain generated factual labels or
annotation state; the handoff manifest records their updated hashes.

AraStance is CC BY 4.0; AraFacts is CC BY-NC 4.0 (noncommercial).
See [attribution](data/DATASET_ATTRIBUTION.md) and
[recovery provenance](data/recovered/RECOVERY_PROVENANCE.md).
Existing FLEURS audio fixtures are from `google/fleurs` under CC BY 4.0.
Some original data and derived copies are deliberately Git-ignored because
they contain private material; a Git checkout alone is not a complete handoff.
Do not publish those files. No project-wide software license is asserted.

`Legacy reports` contains mixed historical ASR, environment, source-provenance
and refactoring evidence, not current instructions. Its descriptions of removed
workflows and file inventories are historical references only.
