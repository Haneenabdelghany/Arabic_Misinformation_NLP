# Reproducibility and Validation Record

## Baseline

- Branch: `main`
- HEAD: `e245b96d4b1336b551de452c3190caeabe34edf9`
- Captured pre-existing Git status: 321 entries (12 modified, 309 untracked).
- The baseline record is in the session workspace at `files\phase_g1_baseline.json`; this audit did not rewrite or normalize the pre-existing working tree.

## Checks performed

- Enumerated metadata (relative path and byte size only) for 475 files while pruning `data\`, `audio\`, `.git\`, environment/cache directories, and staging.
- Read selected source and documentation files and parsed active notebook source cells using `notebook_source.read_notebook_sources`. This streaming helper skips saved outputs rather than decoding them.
- Recorded actual notebook source cell IDs/counts and local import relationships.
- Copied the active notebooks as raw files and compared source-cell structure/text through the source-only reader. No output text or output hash was collected.
- Copied the selected Phase A–F evidence directories and support files into a separate staging folder.
- Read the real authorization registry JSON only to confirm its schema and empty grant list. It remains unchanged; no authorization was requested, created, or activated.

## Not performed

- No dataset path under `data\` or `audio\` was traversed, opened, listed, hashed, copied, or used to infer Test properties.
- No notebook outputs were decoded, displayed, or independently hashed.
- No Python tests, notebooks/cells, training, model loading, inference, prediction, evaluation, or transcription were run.
- No package installation, model download, online retrieval, Git commit, push, authorization change, or source-code change was performed.

## Integrity and state

The staged notebook files were created with raw file copies. The source-only parser confirms matching cell IDs and source text. Because saved outputs were outside scope, no claim is made from output-content inspection or output hashes; the original notebook files remain unchanged.

The `FILE_INTEGRITY_REPORT.json` records hashes only for copied non-notebook files, source-cell fingerprints for active notebooks, and staged relative paths. It does not hash `data\`, `audio\`, or notebook output bytes. The real registry and selected phase-evidence files are reported as copied/unchanged without changing their source versions.

The only project-tree additions are the Phase G.1 report directory and the `submission\clean_submission_20261220T124916Z\` staging directory. Pre-existing modified/untracked files were not cleaned, overwritten, or deleted.

## Reproducibility limitations and status

End-to-end reproduction is blocked by external datasets, audio, model weights, environment-specific CUDA components, and absent authorization. The real registry is schema version 1 and empty; `safety_policy.py` expects schema version 2. This audit leaves that mismatch untouched and reports it as a fail-closed dependency, not as authorization.

The static source map cannot validate dynamic imports, runtime dependency resolution, network providers, or model behavior. Phase F's historical 14 mocked ASR-security tests are cited only as prior evidence and were not rerun here. Dense embedding weights remain deferred and are not represented as fixed.

**Final Phase G.1 status: `PHASE_G1_PARTIAL — UNRESOLVED DEPENDENCIES REMAIN`.** Stop here; Phase G.2 and all model execution remain out of scope.
