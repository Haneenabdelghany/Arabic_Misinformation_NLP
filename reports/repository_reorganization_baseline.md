# Repository Reorganization Baseline

**Inspection date:** 2026-12-08  
**Local project folder:** `D:\term 7\NLP\Final project\Arabic_Misinformation_NLP-main\Arabic_Misinformation_NLP-main`

## Gate and Git state

The inspected local folder is **not a Git working tree**: it has no `.git`
directory, and neither it nor its parents in `D:\term 7\NLP` provide Git
metadata. Consequently, a local branch, working-tree status, index, history,
and remote URL cannot be obtained. Do not initialize Git in this exported
folder or push it as-is: that would manufacture history and cannot establish
which local changes are intentional or whether they conflict with the remote.

The authenticated GitHub API identifies the intended private repository as
`https://github.com/Haneenabdelghany/Arabic_Misinformation_NLP`, default branch
`main`, latest observed commit `71952cee0d14b63e3084858568c172b775ec6ded`
(merge of PR 1), with remote branches `main`,
`data-speech-context` and `input-data-agent`. The remote tree has 13 files;
the local export has 87 files totaling 489,276,707 bytes, including data,
review artifacts, results and reports absent from that remote tree. The local
notebook, requirements and dataset-attribution file also differ in size from
their remote counterparts. Therefore the local snapshot is **not demonstrated
to match** the remote branch.

**Stop condition:** repository reorganization, staging, branch creation,
commit and push are not safe until the user provides the actual Git clone/
worktree or confirms a specific, safe way to reconnect this export to its Git
history. No source, dataset, notebook, package or GitHub content was changed
as part of this inspection; this baseline report is the only new project file.

## Current directory tree

The tree below excludes the Python environments and generated `__pycache__`.
No extracted `Human_Review_Package` directory was present at the final
inspection; `Human_Review_Package.zip` is present.

```text
.
|-- Data_and_Speech_Pipeline.ipynb
|-- HANEEN_HUMAN_REVIEW_GUIDELINES.md
|-- Human_Review_Package.zip
|-- README.md
|-- requirements.txt
|-- haneen_phase1_extension.py
|-- haneen_phase1_validation.py
|-- haneen_recover_arafacts.py
|-- audio/
|   `-- fleurs_ar_eg/
|       |-- audio_manifest.json
|       `-- sample_01.wav ... sample_20.wav
|-- data/
|   |-- DATASET_ATTRIBUTION.md
|   |-- annotations/
|   |-- processed/
|   |   |-- metadata/
|   |   `-- splits/
|   |-- raw/
|   |-- recovered/
|   |   |-- arafacts_2022/
|   |   `-- arastance_2022/
|   `-- splits/
|-- reports/
|-- results/
`-- tests/
```

There are 87 files outside the excluded environments/caches. Approximate
per-directory inventory: 46 under `data`, 21 under `audio`, eight at the
project root, eight under `reports`, two under `results`, and two under
`tests`. Total scanned size is about 466.6 MiB. The largest file is
`data\processed\canonical_record_index.jsonl` (~97.7 MiB).

## Notebook inventory

There is one notebook: `Data_and_Speech_Pipeline.ipynb` (nbformat 4.5;
131 cells, 35 cells with an execution count and 317 saved output objects).
Its purpose is the end-to-end data/speech foundation and context-analysis
development, plus the later validation, human-review and Input & Data Agent
additions.

Its major sections, in notebook order, cover environment setup; AraFacts and
AraStance acquisition and auditing; encoding diagnosis/repair; quality
control, standardization and evidence annotation; text preprocessing, EDA
and leakage-aware splits; speech transcription and ASR evaluation; the
four-class context-analysis layer and evaluation collection; Haneen Phase 1
validation and review; and Shaza's Input & Data Agent and tests.

**Preserve all 317 saved outputs as historical evidence.** The acquisition,
preparation, export, evaluation and review cells contain download/write
operations and must not be blindly executed. In particular, notebook cells
9/13 acquire datasets, 41/61/65/69/73 prepare annotation/data outputs,
85 exports split data, 89 initializes/runs ASR, 93 evaluates ASR, 97 adds
annotations, 101 loads the configured NLI model, 110 prepares evaluation
records, and 116 initializes recovery/review state. This is a static
side-effect map, not authorization to run those cells.

## Python sources and tests

Root Python modules:

- `haneen_phase1_validation.py`: read-only validation of exported data,
  mappings, labels, relationships, preprocessing and leakage.
- `haneen_phase1_extension.py`: recovery/provenance and human-review
  functions, including manifest, draft, review and correction logic.
- `haneen_recover_arafacts.py`: checksum-verified reconstruction of AraFacts
  source exports; uses write-once output behavior.

Tests: `tests\test_haneen_phase1_validation.py` and
`tests\test_haneen_phase1_extension.py`; the previously executed suite has
25 tests. The extension module shares exact same-name function definitions
with the notebook; the test suite imports the module. This is intentional
testable/module compatibility overlap and should not be removed without
preserving notebook behavior and test coverage. The AraFacts recovery module
is a distinct standalone, checksum-guarded implementation.

The notebook itself contains the Input & Data Agent and its individual and
synthetic integration tests. In the previous safe execution, 21 synthetic
agent checks and nine input-validation cases passed. The real-audio tests
depend on the present audio fixtures and must be run only against a copy or
with verified non-writing behavior.

## Data, metadata and source provenance

- `data\raw`: original AraFacts CSV and AraStance train/validation/test CSVs.
- `data\recovered`: pinned AraFacts parquet and reconstructed source CSVs,
  recovered AraStance CSVs, source mapping/proposal files, and
  `RECOVERY_PROVENANCE.md`.
- `data\processed`: repaired AraFacts export, 10,285-record canonical
  index, source records, standardized candidates, modeling handoff metadata,
  and a second set of six task split exports.
- `data\splits`: metadata plus train/validation/test exports for
  claim credibility, document relevance and document verification.
- `data\annotations`: source-quality review, context candidates/proposals/
  evaluation collection, 300-record Human Review manifest versions 1-4,
  verification pilot and current review/progress files.
- `audio\fleurs_ar_eg`: manifest and 20 WAV fixtures.
- `results`: ASR evaluation JSON and current evidence batch JSONL.

The current read-only call to `haneen_phase1_validation.run_validation(...,
save=False)` passed available-export integrity, all nine split checks,
cross-task relationships, preprocessing, label mappings, original-text
comparison and exact/normalized split-leakage checks. It reports 2,927
claim-credibility rows (2,049/439/439), 2,258 document-relevance pairs
(1,581/339/338), and 2,051 document-verification pairs (1,436/308/307).
Verification labels remain weak, supplied-document-scoped supervision.
Source/publisher leakage, semantic near-duplicates and independent
claim-evidence/context truth remain unverified. Context integrity is separate
from factual verification.

AraStance is attributed CC BY 4.0. AraFacts is attributed CC BY-NC 4.0 and
must not be treated as unrestricted data. Original and recovered files have
separate provenance purposes and must not be consolidated solely because
their bytes match.

## Human Review and results preservation

Manifest v4 selects 300 records. The current review JSONL is empty (SHA-256
`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`), and
the progress file contains no review drafts. Preserve all manifest versions,
the archive, internal mapping/audit reports and the existing pilot/results.
Do not rebuild or alter the review package or records. Human Review remains a
gate for final training/evaluation decisions.

## Exact duplicate candidates

SHA-256 scanning found five exact duplicate pairs:

| Candidate files | SHA-256 | Initial classification |
|---|---|---|
| `data\raw\arafacts_original.csv`; `data\recovered\arafacts_2022\arafacts_original.csv` | `5623e8e4cdbbb187823c0ed73c3d1ee723369df70e332f8b04e58adcea2b783f` | Source-facing copy and provenance/reconstruction copy; preserve both pending dependency/path and provenance review. |
| `data\processed\arafacts_encoding_repaired.csv`; `data\recovered\arafacts_2022\arafacts_encoding_repaired.csv` | `f078140e0038671675e31815c6720dee5036b93dd31e729522167dc3fd019a24` | Processed artifact and recovered provenance copy; preserve both pending dependency/path review. |
| `data\raw\arastance_train.csv`; `data\recovered\arastance_2022\arastance_train.csv` | `6517c57b701d0df9d2800b8d275ac5fcedac323798c1632322062649670c582b` | Raw import path and pinned-source recovery copy; preserve. |
| `data\raw\arastance_valid.csv`; `data\recovered\arastance_2022\arastance_valid.csv` | `e4cd1b2c7ee96e3ed87810949e28d63186321075a5e7c0eff3254ab171865f67` | Raw import path and pinned-source recovery copy; preserve. |
| `data\raw\arastance_test.csv`; `data\recovered\arastance_2022\arastance_test.csv` | `1f22ba28e9bb302ba8d4a61af764ee126a6c60fa77896f87bb5e590c9f11f240` | Raw import path and pinned-source recovery copy; preserve. |

The human-review zip is a maintained distributable artifact, not a removable
duplicate; its archive contents were inspected without extraction.

## Models, environments and configuration

No model checkpoint is stored in the project tree. The configured notebook
models are Whisper `small` and
`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`; neither configured checkpoint was
present in the checked local cache at the preceding RTX validation. A cached
tiny Whisper model used for infrastructure smoke testing is outside the
repository and is not a project checkpoint.

`.venv-py312` and `.python312-runtime` are present locally and must never be
staged. The Python 3.12 pins and GPU compatibility evidence are documented in
`requirements.txt` and `reports\python312_dependency_compatibility_report.md`.
The Python 3.11 inventory and dependency migration reports are preservation
assets.

## Existing documentation and reports

- Existing docs: root `README.md` (only 27 bytes, a title), human-review
  guidelines, dataset attribution and recovery provenance.
- Existing reports: `haneen_data_readiness_report.json`,
  `haneen_label_provenance_report.json`,
  `haneen_phase1_validation_summary.json`,
  `human_review_internal_mapping.json`,
  `human_review_package_audit.md`,
  `python312_dependency_compatibility_report.md`,
  `rtx5050_full_execution_report.md`, and
  `shaza_input_agent_integration_report.md`.
- Results: `asr_evaluation_results.json` and `current_evidence_batch.jsonl`.
- The package archive contains 111 entries (about 1.93 MB uncompressed);
  it includes reviewer materials and per-record evidence. Treat as protected
  review material.

Several saved reports are stale relative to files present in this inspected
snapshot. The readiness and Phase 1 reports say claim-credibility exports are
missing, while all three now exist and current read-only validation passes.
The RTX report says audio samples and standardized candidates are missing,
while these now exist. Preserve those reports as historical evidence; do not
silently overwrite them. Any refreshed validation must be a new, clearly
dated report.

## Missing repository infrastructure and audit findings

- No `.gitignore`, `pyproject.toml`, `LICENSE`, `CITATION.cff`,
  `CONTRIBUTING.md`, `src/`, `docs/`, `notebooks/`, or `scripts/` directory.
- The private GitHub default branch also has no `.gitignore` and contains
  only 13 tracked paths at the inspected commit.
- No duplicate notebook was found. The five exact CSV pairs above have
  explicit provenance roles; do not delete them without path/reference review.
- Notebook/module helper overlap is documented above and is used by tests.
- No in-project model checkpoint was found. Large tracked assets include
  datasets, audio, review evidence, reports and results; they need individual
  versioning/licensing/privacy decisions before any Git staging.
- A complete staged-diff, ignore, secret, LFS and relative-link audit cannot
  be performed because there is no local Git index/worktree. Do not push this
  export.

## Important SHA-256 baseline

| Asset | SHA-256 |
|---|---|
| `Data_and_Speech_Pipeline.ipynb` | `9e4d6006430eb533fb58e8ac2b2f9317aa1f2459426a290d5edc817bf217c928` |
| `requirements.txt` | `773f55749059ef3cc94aafc8352c4f481b367bb2b1b0791efc4d9a665d94e75c` |
| Human Review manifest v4 | `97227d3f9c706b9198c17b4ab9712901e2ef9a8e28b8661b580e9a9968f88103` |
| Human Review JSONL (empty) | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| Human Review progress | `0d6628489b90deb09e430a146724ce8ecb38d106b339e8d603e207e4384a1e56` |
| Human Review package zip | `669e308a1537123fa458abb8a49351059f9a681a25dcfdd930784518781bb930` |
| ASR evaluation results | `023e789b03e57eb113f311a89c67d24a7f0d963e360eb39fa4e6f1df49924778` |
| Current evidence batch | `85cd322a7df52203d7562ac175d9662ba4266d9b24da7a754cd0135a6c879639` |
| Phase 1 validation module | `16b2ea5750fdb860b1dd193c2eb883eb3e6513563270b5d52ff232895446cfc7` |
| Phase 1 extension module | `ce13016c261bfa9ec26c61c6647bcb3e0f498e14cefc4ebac37e599f625d3d4d` |

## Next safe prerequisite

Open the authoritative local Git clone/worktree for this project (with its
existing `.git` metadata, branch and user changes intact). Re-run status and
remote-divergence checks there and compare its protected hashes before
planning file moves. Until that worktree is available and the local/remote
relationship is verified, no reorganization or GitHub push is authorized by
this baseline.
