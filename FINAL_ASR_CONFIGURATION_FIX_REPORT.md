# Final ASR Configuration Fix Report

## Outcome and root cause

The central configuration no longer requires `final_manifest_hash` or an evaluation manifest. The default `RUN_ASR_RESEARCH = False` is unchanged.

Reorganization had moved `FINAL_ASR_CONFIG` ahead of its hash producer. The original research cell calculated `final_manifest_hash` before constructing the dictionary; the central cell instead referenced this still-undefined variable, including indirect references through `FINAL_EVALUATION_CONFIGURATIONS`.

## Exact cells modified

Positions are one-based in the current 431-cell notebook; IDs are stable.

| Cell | ID | Change |
|---|---|---|
| 7, Markdown | `7c4ffefce747` | Explain static settings versus runtime configuration instead of describing the now-fixed blocker. |
| 9, code | `020bb03e` | Replace the manifest-bound dictionary with static `FINAL_ASR_SETTINGS`; make the evaluation model list reference those static settings. Keep paths centralized. Move recorded development metrics out of the central cell. |
| 316, Markdown | `bbb7f658a7e1` | Explain manifest validation, digest comparison, exclusive writes, and historical-output protection. |
| 317, code | `2ef6e1b9` | Validate the actual manifest before calculating its hash and constructing `FINAL_ASR_CONFIG`; preserve all original final-configuration fields and values. Check historical digests and refuse changed manifests. Reuse an identical frozen configuration, or create it exclusively. Refuse evaluation into an existing historical results path. |

No cell was added, removed, reordered, or executed for model inference. The original notebook was not recreated or changed. Saved notebook outputs were not regenerated or cleared.

## Configuration and execution order

1. Central settings define the unchanged model, device, precision, decoding parameters, paths, and default execution mode without artifact reads.
2. The guarded held-out cell requires `ASR_OPT_MANIFEST` to be a file. Its error identifies the required path, pinned Parquet prerequisite, original benchmark exclusions, and separate-artifact regeneration requirement.
3. Read the file bytes. Unreadable files raise an explicit filesystem exception with the path. Malformed JSON raises a chained, manifest-specific `ValueError`.
4. Validate dataset/configuration/revision, seed, declared development/held-out counts, required record text fields and audio digest format, and partition counts.
5. Calculate SHA-256 from those exact bytes. Compare against `evaluation_manifest_sha256` in an existing frozen configuration and `manifest_sha256` in existing held-out results; print each matching source, or raise a mismatch error without writing.
6. Construct `FINAL_ASR_CONFIG` from static settings plus the original recorded development-selection fields and `"evaluation_manifest_sha256": final_manifest_hash`.
7. Retain the existing research prerequisites and verify that the loaded development/held-out records match the validated manifest. Compare an existing frozen configuration for equality or create a missing one using exclusive mode.
8. If held-out results already exist, raise `FileExistsError` before inference rather than replace them. Otherwise the existing evaluation workflow continues; its final results write also uses exclusive mode.

The downstream research-only agent check still reads `FINAL_ASR_CONFIG` after the guarded evaluation stage. Ordinary agent deployment continues to use its existing `DEPLOYMENT_ASR_CONFIG` path and does not require the evaluation manifest. No downstream research cell should be run after its prerequisite evaluation cell has stopped.

## Manifest and hash status

| Artifact | Availability |
|---|---|
| `audio/fleurs_ar_eg_optimization/optimization_manifest.json` | Missing; neither invented nor regenerated. |
| `data/raw/fleurs_ar_eg_test_6989e5b.parquet` | Missing; not downloaded. |
| `audio/fleurs_ar_eg/audio_manifest.json` | Present, but describes the original benchmark and is not substituted. |
| `results/asr_final_configuration.json` | Present and preserved. |
| `results/asr_final_heldout_evaluation.json` | Present and preserved. |

The existing configuration and held-out results record the historical digest:

`3735b31cdd299b009195cd993d916825753189831c1059410cf0e3f47ba79908`

This is recorded provenance, not a freshly verified manifest hash. No successful manifest/configuration-building path or recovered-manifest hash match is claimed. If the original is recovered, the runtime comparison will verify its bytes against historical evidence. A regenerated manifest with different bytes must not be used to replace historical artifacts or presented as the same evaluation.

## Validation executed

Focused checks used the available Python 3.11.9 interpreter with the installed NumPy, PyTorch, and nbformat packages. These are configuration-level checks, not certification of the project's Python 3.12 GPU environment.

| Check | Result |
|---|---|
| Notebook schema and compilation of all 251 code cells | PASS |
| Reproduce original central-cell `NameError` from pre-fix committed code | PASS: reproduced `final_manifest_hash` NameError |
| Execute the complete corrected central cell, with file reads forbidden | PASS: no manifest/hash/configuration runtime dependency |
| Execute the complete guarded evaluation cell with research disabled | PASS: skipped, with no runtime configuration created |
| Execute the real missing-manifest branch with research enabled | PASS: intentional, actionable `FileNotFoundError` before model imports or other research-state dependencies |
| Malformed JSON, invalid encoding, JSON list root, and missing metadata | PASS: four temporary negative fixtures rejected before hash/configuration construction |
| Unreadable-manifest failure | PASS: path-specific `PermissionError` propagated; no fallback |
| References and execution order | PASS: runtime hash/configuration are first defined in cell 317; static evaluation settings no longer read them; downstream configuration use remains research-guarded |
| Original configuration contents | PASS: AST comparison confirms all 18 original fields and their symbolic values are preserved across the static/runtime dictionaries |
| Historical write protections | PASS: existing-output preflight and exclusive configuration/results write modes inspected |
| SHA-256 preservation | PASS: all 85 existing files under `audio`, `data`, `results`, and `reports` unchanged across validation |
| Legitimate manifest success path, digest match, GPU inference, or full evaluation | NOT RUN: required original manifest unavailable |

Failure fixtures were temporary malformed inputs, not replacement evaluation manifests. They were removed automatically. No model was loaded, no dataset or annotation was modified, and no experimental result was generated.

## Remaining limitations and changed files

- Restore the original optimization manifest and matching audio to verify historical identity. Legitimate regeneration needs the pinned FLEURS source, original exclusions, sampling and partition procedure, and separate provenance/output handling.
- The original workflow's other documented runtime/resource limitations are outside this narrowly scoped fix.
- The original configuration fix modified only `Data_and_Speech_Pipeline_Reorganized.ipynb` and added this report. It preserved the pending documentation audit and was not committed or pushed at that stage.

## Follow-up: held-out preview in a Git checkout

Cell 320 (`e14e2885`) had a separate `FileNotFoundError`: it required the
untracked optimization manifest to show even the five transcript comparisons
already stored in the held-out results JSON. It now always shows those saved
comparisons when the results file is available. Audio is optional and plays
only if the manifest matches the recorded evaluation digest and the selected
clip matches the checksum in that manifest. The research evaluation guard
and artifact requirements are unchanged.

The original preview failure was reproduced against the published notebook.
The updated cell displayed all five saved comparisons without the manifest or
audio. In-memory test fixtures also verified that a mismatched manifest,
missing clip, or mismatched clip cannot trigger playback. No original
optimization manifest or complete clip collection was recovered, no audio
playback was verified with them, and no evaluation was rerun. The five clips
embedded in the previously published notebook output are retained; they are
not the full evaluation collection.
