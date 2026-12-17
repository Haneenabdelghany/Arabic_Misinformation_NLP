# Arabic Claim Analysis and Evidence Retrieval System with Speech Input

Open the [current annotated notebook](Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb).
It has 151 cells, including a Markdown explanation immediately above each code
cell. The original 95-cell notebook is a separate file.

The notebook preserves four logical agents: Shaza (input and speech), Jana (evidence
retrieval), Haneen (claim-evidence analysis), and the Orchestrator
(structured handoffs, retrieval failures and an abstaining final report).
This is research code, not independently validated factual verification.

## Notebook workflow

1. **Data and speech:** local source checks, original-label exploration,
   unchanged Arabic preprocessing, ASR and confirmation-enabled Input Agent.
2. **Original labels and scope:** AraFacts source labels and metadata;
   AraStance Agree, Disagree, Discuss and Unrelated. Existing binary relevance
   assignments support retrieval evaluation, not factual classification.
3. **Jana:** partition-linked word/character TF-IDF hybrid retrieval,
   exact passages, source identification and judged-pool evaluation.
   Dense retrieval is not configured.
4. **Evaluation and Haneen:** saved ASR/retrieval results, a single
   frozen pretrained baseline followed by the full-data stance training run
   and best-checkpoint pre/post comparison, plus an opt-in multi-agent demonstration.
   Earlier experiment artifacts remain separate from the current notebook.

See [notebook structure](NOTEBOOK_STRUCTURE.md),
[research workflows](docs/research_workflows.md), and
[ASR configuration](ASR_CONFIGURATION.md) for execution boundaries.
For inference, execute Modules 01–06 and stop before the supporting subsystem.
Build a Validation corpus once and reuse it across requests; its runtime mode
excludes upstream Test sources. Do not use Run All: the training cell already
has approval enabled and starts a new timestamped experiment when executed.
Saved outputs are historical, including an interrupted training run.

Haneen reports learned stance and frozen NLI entailment/contradiction/neutral
relations separately, with evidence passages, uncalibrated scores, uncertainty,
and abstention. NLI is not factual truth.
Context comparison is not currently implemented; context stays unverified. It creates no
supervised class. ARAFA and project-wide generated factual labels are excluded.
The current notebook does not implement human/manual annotation or automated
claim review; the existing repository's separate review materials are retained.

## Supporting infrastructure

The notebook contains its speech, input-agent, retrieval, evaluation, contracts
and validation implementations; it does not import project-local modules.
`haneen_recover_arafacts.py` remains an independent provenance utility using
`haneen_phase1_extension.py` and `haneen_phase1_validation.py`, not a setup step.
The former `shaza_input_agent.py` and `haneen_retrieval_evaluation.py` supplied
historical module implementations; their active equivalents are in the notebook.

## Environment and validation

`requirements.txt` records the historical Windows/Python 3.12 environment;
`requirements-gpu-windows.txt` is only a GPU supplement. The saved Transformer
experiment records its separate Python 3.11 environment in the notebook.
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
audio fixtures, historical retrieval outputs and stance checkpoints remain.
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
