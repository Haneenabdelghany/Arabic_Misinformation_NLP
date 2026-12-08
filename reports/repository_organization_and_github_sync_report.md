# Repository organization and GitHub synchronization

## Status

**BLOCKED for full publication and default-branch integration.** The
authoritative snapshot contains a private invitation in multiple original
data and review artifacts. Publishing those files would expose it; changing
them would violate the preservation requirement. The safe subset is kept on
the clearly named `safe-partial-snapshot-20261208` branch, not presented as
the complete authoritative snapshot. The safe payload was pushed and its
GitHub tree verified. `main` has not been changed by this migration.

The private invitation is not reproduced in this report. All affected files
remain intact in the local snapshot and verified backup. Full synchronization
requires an owner-approved resolution that preserves both privacy and the
original artifacts; it cannot be claimed complete by omitting those files.

## Snapshot, backup, and remote history

- Authoritative source:
  `D:\term 7\NLP\Final project\Arabic_Misinformation_NLP-main\Arabic_Misinformation_NLP-main`
- Complete backup:
  `D:\term 7\NLP\Final project\Arabic_Misinformation_NLP-authoritative-backup-20261208-1847\snapshot`
- Full streaming SHA-256 manifest:
  `D:\term 7\NLP\Final project\Arabic_Misinformation_NLP-authoritative-backup-20261208-1847\snapshot_sha256.jsonl`
- Backup verification:
  `D:\term 7\NLP\Final project\Arabic_Misinformation_NLP-authoritative-backup-20261208-1847\backup_verification.json`
- Independent Git working copy:
  `D:\term 7\NLP\Final project\Arabic_Misinformation_NLP-authoritative-git-worktree-20261208`
- Target private repository:
  `https://github.com/Haneenabdelghany/Arabic_Misinformation_NLP.git`

The backup verification matched **52,154 files and 6,795,784,083 bytes**,
including both Python 3.12 environment trees. It also checked 5,560
directories and recreated the one internal runtime junction with its target
inside the backup. All 88 non-environment snapshot files were subsequently
rehashed; the original snapshot matched the backup. The copied working tree
also matched, apart from the intentionally rewritten README. The backup is a
file-preservation copy; independent portability of the virtual environment
was not tested.

At the start of this work, GitHub `main` was
`71952cee0d14b63e3084858568c172b775ec6ded`. During the backup, PR #2
merged the genuine Shaza contribution into `main`, advancing it to
`0d696b355639838e29d8536939c7d09454f3f0bf`. Both remote trees and the
concurrent update metadata are recorded next to the backup. The working copy
was cloned from the newer commit and preserves its history. No remote-only
tracked file was missing from the local snapshot.

The local safe-subset payload commit is
`fdb27423f4ffea89781f7186ea083eb86d4dde06`; it was pushed as a descendant
of the newer `main`. GitHub returned the matching tree
`05ee161088652468b1de5acf1994e559a9be0775` with 76 files, and the protected
paths checked were absent. `main` remained at
`0d696b355639838e29d8536939c7d09454f3f0bf`.

The final partial-branch commit containing this report is the branch tip; its
exact SHA can be obtained with
`git ls-remote --heads origin safe-partial-snapshot-20261208`. There is
**no final authoritative `main` commit** from this work while the privacy
blocker remains unresolved.

## Organization and preservation

- Added `.gitignore`, `.gitattributes`, and `docs\research_workflows.md`.
  Rewrote `README.md` with the project map, setup, safe checks, taxonomy,
  licensing, review gate, and explicit partial-checkout warning.
- Added this report. Relative to the original local snapshot, those three
  files and this report are additions; `README.md` is the only modified
  original file. No original data, annotation, split, result, notebook cell,
  or saved output was edited or regenerated.
- Kept the only existing notebook at its original path. It remains 131 cells,
  35 code cells, and 317 saved output objects. The new documentation maps its
  data, speech, context, review, and agent sections instead of making
  duplicate notebooks or breaking their dependencies.
- The newly merged upstream notebook has 121 cells and 256 saved outputs.
  All 111 older upstream cell sources and all ten new upstream cell IDs are
  present locally. Three of the new agent test cells were deliberately
  adapted during the earlier integration, documented in
  `reports\shaza_input_agent_integration_report.md`.
- The snapshot's `data\splits\dataset_metadata.json` differs from the remote
  baseline only in line endings. Its exact local bytes are retained; no split
  assignments or label mappings were changed. `.gitattributes` prevents Git
  from normalizing audited bytes.
- Five identical raw/recovered CSV pairs were retained because their paths
  and provenance roles differ. No notebook or dataset duplicate was deleted.
- Original historical reports are preserved, including statements that were
  accurate when written but are now stale. The earlier baseline's instruction
  to stop for lack of Git metadata is superseded by the owner's explicit
  authorization and the separate genuine-history working copy.

### Protected hashes

| Original asset | SHA-256 |
|---|---|
| `Data_and_Speech_Pipeline.ipynb` | `9e4d6006430eb533fb58e8ac2b2f9317aa1f2459426a290d5edc817bf217c928` |
| `requirements.txt` | `773f55749059ef3cc94aafc8352c4f481b367bb2b1b0791efc4d9a665d94e75c` |
| Human Review manifest v4 | `97227d3f9c706b9198c17b4ab9712901e2ef9a8e28b8661b580e9a9968f88103` |
| Human Review JSONL, empty | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| Human Review progress | `0d6628489b90deb09e430a146724ce8ecb38d106b339e8d603e207e4384a1e56` |
| `Human_Review_Package.zip` | `669e308a1537123fa458abb8a49351059f9a681a25dcfdd930784518781bb930` |
| `results\asr_evaluation_results.json` | `023e789b03e57eb113f311a89c67d24a7f0d963e360eb39fa4e6f1df49924778` |
| `results\current_evidence_batch.jsonl` | `85cd322a7df52203d7562ac175d9662ba4266d9b24da7a754cd0135a6c879639` |
| `reports\python312_dependency_compatibility_report.md` | `baa2453cac8c02b2f934990cfa95e0a1bb1c55f52ddeac4b23b322a4ea2f3453` |
| `reports\rtx5050_full_execution_report.md` | `89f0f682edcb22b6309a05e4a4932f767ae34774f2384fa64572c8773183be28` |
| `reports\shaza_input_agent_integration_report.md` | `e6d49b9a7b5559ee80a95be5f50e439779169488082e88f06063c146d865f8ce` |

## Newly executed validation

| Check | Result and scope |
|---|---|
| Full backup and snapshot comparison | PASS: all 52,154 backed-up files matched SHA-256; all 88 original non-environment files were subsequently reverified. |
| Python 3.12 dependencies | PASS: the existing `.venv-py312` ran `python -m pip check`; no broken requirements. No environment was recreated. |
| Python and notebook syntax | PASS: five Python files compiled, notebook schema validated, and all 35 code cells compiled after IPython transformation. No notebook cell was run or saved by this check. |
| Independent unit tests | PASS: 25 tests using temporary synthetic review records, both in the complete working snapshot and in a clean staged checkout. |
| Input & Data Agent | PASS WITH LIMITATIONS: nine existing input cases and 21 synthetic integration checks passed. The existing PyAV decoder read FLEURS `sample_05.wav` (133,440 samples at 16 kHz). No real ASR model inference or Arabic accuracy test was run here. |
| Four-class context structure | PASS WITH LIMITATIONS: all four existing output outcomes and rejection of `MISLEADING_CONTEXT` as a factual base label were checked with controlled sentence responses. This is not pretrained-model inference or evaluation. |
| Complete local data validation | PASS for all available-export integrity, nine split completeness, mappings, relationships, preprocessing, original-text comparison, and exact/normalized split-leakage checks using `run_validation(save=False)`. Source/publisher leakage, semantic near-duplicates, and independent factual/context ground truth remain UNVERIFIED. |
| Clean staged-checkout validation | LIMITATION: the same 25 tests passed and nine splits were present, but three referenced original-data files are absent and original-text comparison is UNVERIFIED. This confirms the branch is not a complete handoff. |
| Staged tree and privacy | PASS WITH LIMITATIONS: 76 index entries matched their working-file Git blob IDs; 70 paths changed against the new remote base and none were deleted. A scan of the staged tree, nested review archive, common credential patterns, and the known invitation token found no matches. WAV payloads were not text-scanned; a pattern scan is not a guarantee of no sensitive content. |
| Documentation paths | PASS: local Markdown links and the documented protected-file ignore rules were checked. |

The complete local validation counted 2,927 claim-credibility rows, 2,258
document-relevance pairs, and 2,051 document-verification pairs. Verification
labels remain weak, supplied-document-scoped supervision. Context integrity
is separate from factual verification, and `MISLEADING_CONTEXT` is not an
independently annotated supervised class.

The first controlled-context probe lost literal Arabic through the Windows
shell encoding and failed. Encoding-safe Unicode inputs were then used and
all five controlled assertions passed; no project code was changed. The
initial privacy scan also identified an escaped copy of the private
invitation in `data\processed\standardized_candidates.jsonl`; it was added to
the exclusion list and the subsequent staged scan passed.

The full `git diff --check` reports one pre-existing Markdown hard break at
line 3 of `reports\repository_reorganization_baseline.md`; the historical
file was retained byte-for-byte. The check passes for every other staged file
and for all newly authored documentation. No training, final evaluation,
real Human Review submission, data recovery, or split generation was run.

## Protected local-only files

These 12 existing files contain the private invitation and are ignored:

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

Also local-only: `data\annotations\haneen_human_review.jsonl`,
`data\annotations\haneen_review_progress.json`, and
`reports\human_review_package_audit.md`. Future review audit files, local
environments, caches, and credentials are ignored as well. The excluded
canonical index is 102,465,381 bytes. The largest included file is
50,296,551 bytes; no Git LFS conversion was necessary.

## Exact changes relative to the newer remote base

`A` means added from the local snapshot or newly authored; `M` means the
authoritative local version replaced the older remote version. No remote
tracked files were deleted. The report itself is an additional new file.

```text
A .gitattributes
A .gitignore
M Data_and_Speech_Pipeline.ipynb
A HANEEN_HUMAN_REVIEW_GUIDELINES.md
A Human_Review_Package.zip
M README.md
A audio\fleurs_ar_eg\audio_manifest.json
A audio\fleurs_ar_eg\sample_01.wav
A audio\fleurs_ar_eg\sample_02.wav
A audio\fleurs_ar_eg\sample_03.wav
A audio\fleurs_ar_eg\sample_04.wav
A audio\fleurs_ar_eg\sample_05.wav
A audio\fleurs_ar_eg\sample_06.wav
A audio\fleurs_ar_eg\sample_07.wav
A audio\fleurs_ar_eg\sample_08.wav
A audio\fleurs_ar_eg\sample_09.wav
A audio\fleurs_ar_eg\sample_10.wav
A audio\fleurs_ar_eg\sample_11.wav
A audio\fleurs_ar_eg\sample_12.wav
A audio\fleurs_ar_eg\sample_13.wav
A audio\fleurs_ar_eg\sample_14.wav
A audio\fleurs_ar_eg\sample_15.wav
A audio\fleurs_ar_eg\sample_16.wav
A audio\fleurs_ar_eg\sample_17.wav
A audio\fleurs_ar_eg\sample_18.wav
A audio\fleurs_ar_eg\sample_19.wav
A audio\fleurs_ar_eg\sample_20.wav
M data\DATASET_ATTRIBUTION.md
A data\annotations\arastance_quality_review.jsonl
A data\annotations\context_evaluation_candidates.csv
A data\annotations\context_expansion_proposals.jsonl
A data\annotations\context_review_candidates.jsonl
A data\annotations\haneen_review_sampling_manifest.json
A data\annotations\verification_annotation_pilot.jsonl
A data\processed\metadata\modeling_handoff_manifest.json
A data\processed\splits\document_relevance_test.jsonl
A data\processed\splits\document_relevance_train.jsonl
A data\processed\splits\document_relevance_validation.jsonl
A data\processed\splits\document_verification_test.jsonl
A data\processed\splits\document_verification_train.jsonl
A data\processed\splits\document_verification_validation.jsonl
A data\raw\arastance_test.csv
A data\raw\arastance_train.csv
A data\raw\arastance_valid.csv
A data\recovered\RECOVERY_PROVENANCE.md
A data\recovered\arastance_2022\arastance_test.csv
A data\recovered\arastance_2022\arastance_train.csv
A data\recovered\arastance_2022\arastance_valid.csv
A data\recovered\arastance_export_source_mapping.jsonl
A data\recovered\notebook_annotation_proposals.json
A data\splits\claim_credibility_test.jsonl
A data\splits\claim_credibility_train.jsonl
A data\splits\claim_credibility_validation.jsonl
M data\splits\dataset_metadata.json
A docs\research_workflows.md
A haneen_phase1_extension.py
A haneen_phase1_validation.py
A haneen_recover_arafacts.py
A reports\haneen_data_readiness_report.json
A reports\haneen_label_provenance_report.json
A reports\haneen_phase1_validation_summary.json
A reports\python312_dependency_compatibility_report.md
A reports\repository_reorganization_baseline.md
A reports\rtx5050_full_execution_report.md
A reports\shaza_input_agent_integration_report.md
M requirements.txt
A results\asr_evaluation_results.json
A results\current_evidence_batch.jsonl
A tests\test_haneen_phase1_extension.py
A tests\test_haneen_phase1_validation.py
```

## Remaining work

Resolve the private-invitation disclosure and provide the protected artifacts
through an approved channel before treating GitHub as a complete authoritative
handoff. Do not integrate the incomplete branch into `main` as if it were the
full snapshot. Final labels, splits, model training, and final evaluation
remain gated on the external TA Human Review.
