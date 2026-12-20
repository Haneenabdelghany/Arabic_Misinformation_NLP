# Staging Contents and Omissions

## Staging target

`submission\clean_submission_20261220T124916Z\` is a separate copy. It is not the authoritative source tree. No original notebook, source module, dataset, label, registry, manifest, or previous report was edited by Phase G.1.

## Included

- Three active notebooks, copied as raw files without decoding saved outputs.
- Current root Python modules required directly or indirectly, project configuration, pinned requirements, and tests as source files.
- Updated staging-only `README.md`, `NOTEBOOK_STRUCTURE.md`, and `ASR_CONFIGURATION.md`.
- Current markdown documentation, excluding outdated workflow instructions that conflict with the current source.
- The unchanged empty `safety\authorization_registry.json`.
- Complete selected evidence directories for the automated conflict policy, central safety closure, Phase A, Phase B, Phase D, Phase E, and Phase F.
- `results\haneen_stance_deployment.json` and the `results\stance_deployments\` JSON pointers only; no checkpoint weights.
- `reports\phase_g1\` contains the Phase G.1 reports and inventory produced by this audit.

Phase A–F artifacts are historical evidence. Their presence does not authorize rerunning their scripts or manually adjudicating any conflict.

## Excluded

| Exclusion | Reason |
|---|---|
| Entire `data\` and `audio\` trees | Locked/local data and audio; not traversed or copied. This deliberately does not enumerate their contents. |
| Model/checkpoint binaries (`.safetensors`, `.pt`, `.pth`, `.bin`) | Not source dependencies; no model weights are staged. |
| `haneen_speech_pipeline.py` | Separate ASR implementation, not imported by active notebooks; excluded to avoid presenting it as Shaza's protected notebook pipeline. The source file remains untouched. |
| `README-input-agent.md` and `docs\research_workflows.md` | Their described confirmation/review and notebook-workflow details are superseded or conflict with current source/policy. They were not used as current instructions. |
| Root `README.md` source text | The staging copy has a newly written README; the authoritative README remains unchanged because it contains stale run guidance. |
| `.bak*`, `_pre_overnight_backup\`, `overnight_output\` | Backups and generated run output; not needed by the active source path. |
| Python bytecode, caches, virtual environments, temporary/lock files | Generated or machine-specific. |
| Non-Phase-A–F experiment outputs, non-markdown root report payloads, and unrelated result folders | Not needed for the submission's current source/evidence scope; content was not opened. Some may refer to held-out evaluation or private local artifacts. |
| `.env`, credentials, private files | Excluded by design; no secret values were accessed or copied. |

## External dependencies required for actual runtime

The staged source is not self-contained. It relies on local AraStance/AraFacts exports, policy membership manifests, canonical linkage, audio, and model/checkpoint assets. These are not supplied. The requirements files specify Python 3.12 packages but do not supply the local artifacts or authorization. The current registry is empty; therefore, no protected model operation is authorized.

Staging is therefore not ready for End-to-End execution. Restore only through the project's approved data/model provenance process, perform the required authorization review separately, and do not infer that this report grants permission.
