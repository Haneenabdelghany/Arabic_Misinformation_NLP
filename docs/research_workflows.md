# Research workflows and reproducibility

## Existing workflow boundaries

`Data_and_Speech_Pipeline.ipynb` is the single existing integrated notebook.
Its 131 cells and 317 saved output objects were retained. Splitting or moving
it would change paths and execution state dependencies, so the existing
workflow is documented rather than duplicated or rewritten.

| One-based cells | Workflow | Safe-use boundary |
|---|---|---|
| 1-86 | Dataset acquisition, auditing, Arabic preprocessing, annotation preparation, splitting, and exports | Many cells download or write data. Use existing files and assignments; do not rerun preparation or splits. |
| 87-94 | Speech-to-text and ASR evaluation | Model initialization and evaluation have side effects and checkpoint requirements. Saved results are historical. |
| 95-111 | Context proposals, NLI-based context analysis, and evaluation collection | Proposals are not independently reviewed labels. Configured model weights and review are prerequisites for actual evaluation. |
| 112-117 | Haneen Phase 1 validation, provenance, and Human Review | The standalone validator supports `save=False`; review and export cells can write files and must not be run as routine checks. |
| 118-131 | Shaza Input & Data Agent and tests | The agent depends on existing preprocessing and audio functions. Isolated synthetic tests do not establish ASR accuracy. |

The evidence-related notebook code inspects supplied records and prepares
batches; it is not evidence that a standalone production retrieval system
exists. `run_input_agent_v2` is the audio-confirmation handoff interface.
Do not treat unconfirmed audio as a verified claim.

## Data and label provenance

- AraStance supplies human-annotated stance; the project's
  document-verification labels are **weak, stance-derived, and scoped to the
  supplied document**. An unrelated document does not establish that no
  evidence exists elsewhere.
- The existing claim-credibility export has two inherited labels;
  document relevance has two inherited labels; document verification has
  three weak labels. Their mappings and existing split assignments are in
  `data\splits\dataset_metadata.json`. Do not silently remap them.
- Context integrity is a separate dimension from factual verification.
  The current context layer can emit `MISLEADING_CONTEXT`, but no independently
  annotated supervised class for it has been established.
- The 300-record Human Review v4 sample is balanced and non-representative.
  It is not a final evaluation set. No real review should be inferred from
  synthetic unit tests.
- Current local read-only checks cover exact and normalized split leakage,
  mappings, relationships, and preprocessing. Source/publisher leakage,
  semantic near-duplicates, and independent factual/context ground truth
  remain unverified.

`data\DATASET_ATTRIBUTION.md` and `data\recovered\RECOVERY_PROVENANCE.md`
record the AraStance and AraFacts sources, revisions, checksums, and licenses.
The FLEURS audio manifest records the existing `google/fleurs` `ar_eg` test
subset, source revision, sample IDs, and hashes; its
[dataset card](https://huggingface.co/datasets/google/fleurs) states CC BY 4.0.
The audio files are existing fixtures, not proof of Arabic ASR accuracy.

## Protected local artifacts

The owner snapshot and its verified backup retain all original files. The
following local files are intentionally excluded from Git because they
contain a withheld private invitation:

```text
data\annotations\haneen_review_sampling_manifest_v2.json
data\annotations\haneen_review_sampling_manifest_v3.json
data\annotations\haneen_review_sampling_manifest_v4.json
data\processed\arafacts_encoding_repaired.csv
data\processed\canonical_record_index.jsonl
data\processed\claim_credibility_source_records.jsonl
data\processed\standardized_candidates.jsonl
data\raw\arafacts_original.csv
data\recovered\arafacts_2022\arafacts_encoding_repaired.csv
data\recovered\arafacts_2022\arafacts_original.csv
data\recovered\arafacts_2022\train-00000-of-00001-09119bcab074e0b9.parquet
reports\human_review_internal_mapping.json
```

Human Review submissions, drafts, and the internal-only package audit are
also excluded. The reviewer ZIP is a separately prepared blinded transport;
do not give reviewers the internal mapping or audit. The repository and
notebook may contain weak labels and other information that can compromise
blinding, so do not substitute repository access for the reviewer ZIP.
A Git checkout lacking these files is incomplete. Obtain any required
protected files directly from the owner through an approved secure channel;
do not regenerate, redact, or resplit the originals to make a checkout
appear complete.

## Safe validation

Run the commands in the README from the project root using the Python 3.12
environment. `run_validation(save=False)` does not overwrite the saved
reports. The unit tests use temporary synthetic review records, not TA
annotations. Notebook syntax/schema validation is distinct from execution.

The configured Whisper `small` and pretrained context checkpoints were not
present in the checked cache during the earlier RTX 5050 report. That report's
tiny-model synthetic-audio GPU smoke test is not a benchmark, a test of the
configured models, or an Arabic accuracy result. Some historical reports
mention files that appeared later; retain them as records of their dates rather
than treating them as current file inventories.
