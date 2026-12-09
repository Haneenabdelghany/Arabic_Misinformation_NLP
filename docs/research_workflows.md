# Research workflows and reproducibility

## Existing workflow boundaries

`Data_and_Speech_Pipeline_Reorganized.ipynb` is the current integrated notebook.
It has 13 research sections and preserves the earlier notebook's saved outputs
as historical evidence; no results were regenerated during reorganization.
The original notebook filename was removed at the owner's request. See
[`NOTEBOOK_REFACTORING_REPORT.md`](../NOTEBOOK_REFACTORING_REPORT.md) for the
source checksum, structural changes, and validation limits.

| Sections | Workflow | Safe-use boundary |
|---|---|---|
| 01-02 | Overview, imports, configuration, and environment | Use the documented Python environment; do not rerun package installation. |
| 03-05 | Dataset acquisition, integrity, and unified construction | Many cells download or write data. Use existing files and assignments; do not rerun preparation. |
| 06 | Evidence annotation and validation | Review proposals are not approved annotations; do not submit or rebuild reviews. |
| 07-09 | Arabic preprocessing, exploration, and leakage-aware splitting | Existing split manifests are authoritative; do not regenerate final splits. |
| 10 | Speech-to-text and ASR research | Model loading and evaluation have side effects and checkpoint requirements; optional research remains guarded. |
| 11 | Context proposals, NLI, and evaluation collection | Proposals are not independently reviewed labels. Model weights and review are prerequisites for actual evaluation. |
| 12 | Shaza Input & Data Agent and tests | The agent depends on existing preprocessing and audio functions. Synthetic tests do not establish ASR accuracy. |
| 13 | Final validation and research summary | Saved findings are historical, not a new end-to-end execution. |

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

The held-out ASR comparison in section 10 uses the tracked
`results/asr_final_heldout_evaluation.json` and works in text-only mode.
Playback needs the original `audio/fleurs_ar_eg_optimization/optimization_manifest.json`
and its recordings. They are not included in this checkout or interchangeable
with the baseline fixtures under `audio/fleurs_ar_eg`. Recover the original
files and verify their hashes against the saved evidence before using them
for reproduction. The [pinned FLEURS source Parquet](https://huggingface.co/datasets/google/fleurs/resolve/6989e5bd2dc37546a93ae5d857bc04325e6a3738/ar_eg/test-00000-of-00001.parquet)
is an upstream input, not a copy of the missing manifest or its curated audio.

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
