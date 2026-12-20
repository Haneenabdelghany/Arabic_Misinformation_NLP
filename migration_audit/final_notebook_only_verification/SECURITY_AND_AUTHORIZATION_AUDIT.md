# Security and authorization audit

- Static/source-only plus selected synthetic tests; no authorization was granted and no authorization registry/schema was changed.
- The migration test confirmed the registry `active_authorizations` list is empty; it did not inspect Test data. The prior backup record noted a schema-v1 registry while `safety_policy.py` requires schema v2; protected runtime is therefore not validated. No change was made.

## Request-to-response path

1. `run_agentic_verification` optionally converts an `EvidenceCorpus` through `build_runtime_retriever`, constructs `AutonomousSupervisor`, and calls `run` (`agentic-report`).
2. `AutonomousSupervisor.run` is decorated with `authorized_entrypoint("MODEL_INFERENCE", ...)`; `ToolRegistry.call` requires `require_authorized_context("MODEL_INFERENCE")` before signature validation and dispatch (`agentic-supervisor`, `agentic-registry`).
3. The default `internal_retrieval` tool calls notebook `retrieve_evidence`, which ranks through the supplied corpus/ranker. Dense RRF construction uses notebook `DenseRanker`, `E5Adapter.encode_passages`, `encode_query`, and cosine similarity (`phase-a-evidence-api`, `agentic-rankers`, `notebook-migration-e5-adapter`).
4. `build_agentic_report` separates lexical score from semantic similarity and includes retrieval method/model track/revision/checkpoint metadata. `verdict_layer.attach_verdict` runs before the Supervisor returns (`agentic-report`, `agentic-supervisor`).

## Fail-closed/security behaviors

- Explicit E5 track cannot be silently ignored: default method selects dense hybrid when a track is requested; TF-IDF plus E5 track raises; unsupported tracks raise; fine-tuned track without a checkpoint raises. Frozen E5 is blocked while its revision is unpinned (`DENSE_MODEL_REVISION is None`). Downloads are disabled by default; local model access is behind model-inference authorization.
- E5 encoder/ranker entrypoints use `authorized_entrypoint`; Supervisor and registry dispatch have central checks. Caller-supplied registry functions cannot be called through the standard Supervisor path without an active authorized context.
- `source_lookup(..., include_test=True)` denies Test before lookup; evidence corpus building blocks Test absent explicit upstream permission; SafetyPolicy denies Test. Membership, partition, provenance and hash checks are present in notebook source.
- Verdict logic covers relevance, support/contradiction, evidence sufficiency, uncertainty, abstention and rationale. Misleading-context detection is not implemented; the report explicitly disclaims context-integrity assessment without original-presentation comparison.
- Notebook-contained security does not prevent arbitrary execution or introspection in the same process, as specified by the user.

## Remaining verification gaps

- No runtime authorization test was run because authorization may not be granted and the registry/schema must not be changed. Prior snapshot recorded schema v1 versus policy-required v2.
- Corpus building/data-loader setup was source-reviewed but not exercised under authorization. The overall run gate protects the Supervisor path; static checks do not prove every alternate direct helper invocation is protected.
- Source modules remain on disk. Their separate test/tool entrypoints do not inherit notebook-local guards.
- No Test split, model, ASR, classifier, retrieval evaluation, training, or fine-tuning was executed.
