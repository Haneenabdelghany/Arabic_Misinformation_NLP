# Notebook structure

The [current annotated notebook](Arabic_Misinformation_Agentic_Pipeline.ipynb)
has 193 cells, with a Markdown explanation directly above each code cell.
Stable cell IDs identify the notebook entry points; numeric positions can change.
It has seven runtime modules and a supporting training and checkpoint subsystem.
Earlier experiment artifacts are separate from the current notebook.

| Module | Responsibility |
|---|---|
| Data Manager | Resolve the project root, preserve pinned local sources, validate records, retain task-local label mappings, and apply the existing Arabic preprocessing. |
| Input Agent (Shaza) | Accept text or local audio, run the established ASR path when initialized, check transcript reliability automatically, retry/fall back, and abstain when input stays unreliable. No confirmation step. |
| Evidence Retrieval (Jana) | Build and query the local partition-aware corpus, rank source-linked passages (TF-IDF by default; optional BM25, dense and rank-fusion rankers with a Validation-only comparison), and report retrieval limitations rather than claiming unsupported evidence. |
| Analysis Engine (Haneen) | Keep AraStance stance, frozen NLI relations, factual verification, and context integrity semantically distinct; abstain where the available evidence does not justify a verdict. |
| Orchestrator | Call input, retrieval, and analysis in sequence, handle retrieval failure explicitly, and return the components' status and report. |
| Reporting and Evaluation | Provide opt-in retrieval, ASR, and model evaluation and preserve their evaluation boundaries. |
| Agentic AI Integration | Autonomous Supervisor with a registry of real tools; Jana's hybrid retrieval (internal corpus first, real online web search when inadequate); query reformulation, provider switching, loop prevention and automatic abstention; mocked tests, opt-in real online tests and agentic metrics. |

The notebook defines the runtime in cells rather than importing project-local
implementation modules. Run Modules 01–07 in order for inference, then stop
before `supporting-model-training`. Use
`build_evidence_corpus(PROJECT_ROOT, Partition.VALIDATION)` once and pass the
same corpus to `run_agentic_verification` (or the fixed internal-only
`run_notebook_verification`). This excludes evidence linked to
upstream Test without modifying stored assignments. The gated retrieval
evaluation separately keeps the full historical judged-pool protocol.
Audio is handled by `run_input_agent_autonomous`: an unreliable transcript ends in
`ABSTAINED_UNRELIABLE_INPUT`; there is no confirmation or resume step.

## Safe execution and training

The configuration cell enables training and Development checkpoint selection,
while leaving exploration, other evaluations, the runtime demo, and final
Test evaluation disabled. Original AraStance
loading in the normal source-inspection path reads Train and Development, not
Test. The all-split validation and saved project-split overview can read
protected Test exports and are separately gated.

The Haneen supporting subsystem prepares and audits the complete approved
training data, tokenizes it, defines the training loop, and contains exactly
one executable call to `full_data_run_experiment`, in
`haneen-full-data-run-standard`. That call is gated by
`RUN_APPROVED_TRAINING=True` in the saved configuration. It uses the original four AraStance
stance labels; the 2,848 Train rows and eligible 111 Development rows remain
separate, and checkpoint selection uses Development Macro F1. The separate
`haneen-full-data-select-and-plot` cell selects/evaluates only a completed
standard run and requires its approved training setup in the same kernel.

### Pretrained baseline versus fine-tuning

The active experiment has three separate stages. Each gated cell sets its own
approval to `True` so an older value in the kernel cannot skip it. Execute the
existing preparation, audit, tokenization, and training-helper cells in order.

1. `haneen-full-data-baseline-tools` defines the common evaluation protocol;
   `haneen-full-data-baseline` runs frozen pretrained inference before training.
   It saves `pretrained_baseline/evaluation.json` under the new timestamped run.
2. `haneen-full-data-run-standard` requires that baseline and fine-tunes the
   final encoder block plus the existing pooler/classification head. Earlier
   encoder blocks stay frozen. Exact trainable names/counts are saved.
3. With `RUN_APPROVED_SELECTION=True`, run the existing best-checkpoint
   selection cell, then `haneen-full-data-pre-post-comparison`. It reloads the
   best checkpoint and saves `baseline_vs_finetuned/comparison.json` and
   `comparison.csv` in the same run.

Both stages use the same tokenizer, four-way stance prompts, precision,
evaluation records, and encodings. Each saves predictions, uncalibrated
four-class scores, class metrics, confusion matrix, and warmup-excluded
inference time. Protocol mismatches or changed baseline artifacts stop the
comparison. Existing training hyperparameters and original partitions are
unchanged; no Test data enters these stages.

The comparison reports improvements or deterioration, not a promised gain.
Development is also used for checkpoint selection, so these results are not an
untouched generalization estimate. A frozen baseline versus final-block
fine-tuning measures the combined effect of that training configuration;
isolating unfreezing from head-only training requires a separate control.
Enabling the stages does not execute them or produce new results.

`haneen-full-data-comparison-and-test` is an explicit finalization path, gated
by `RUN_FINAL_TEST_EVALUATION=False`; it is not part of model selection or
routine structural validation. Earlier experiment result directories and
checkpoints are historical and are not overwritten by notebook organization.
The previous historical notebook cells are not in the current version.

`haneen-stance-handoff` reads `results/haneen_stance_deployment.json`, verifies
the completed run, Development selection, checkpoint hashes, split identity,
label order, and pinned model metadata. It lazily loads the stance and frozen
NLI models on the first matched request. Subsequent requests reuse the models
without rehashing weights, provided the pointer bytes and local artifact
metadata are unchanged; restart the kernel to switch deployments. Newly
selected deployments are validated before publication and recorded per run.
The selected checkpoint supplies an auxiliary AraStance stance signal; it is
not a factual-truth classifier. NLI is likewise a text-relation signal, and
context integrity remains unassessed without verified original context.

Do not use Run All for routine checks. See
[research workflows](docs/research_workflows.md) and the
[cell-by-cell guide](reports/notebook_cell_by_cell_guide.md) for execution
boundaries and each cell's purpose. Saved outputs are historical and do not
prove that a cell has executed successfully in the current kernel.
