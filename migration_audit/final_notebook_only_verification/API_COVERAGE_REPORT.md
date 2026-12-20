# API coverage report

- Notebook code cells parsed: **86**; syntax errors: **0**.
- API name matching is static evidence, not proof of runtime equivalence.

## `e5_adapter.py`
- APIs inventoried: 12; exact API-name matches: 12; unmatched names: 0.
- Notebook sections: `notebook-migration-e5-adapter`, `agentic-rankers`.
- Matched APIs: `MODEL_NAME`, `DEFAULT_MAX_LENGTH`, `DEFAULT_BATCH_SIZE`, `QUERY_PREFIX`, `PASSAGE_PREFIX`, `FROZEN_E5_TRACK`, `FINETUNED_E5_TRACK`, `VALID_E5_TRACKS`, `E5RetrievalConfig`, `EncoderBackend`, `RankedPassage`, `E5Adapter`.
- Unmatched symbols: none.

## `haneen_evidence_retrieval.py`
- APIs inventoried: 13; exact API-name matches: 13; unmatched names: 0.
- Notebook sections: `phase-a-evidence-api`, `mig-project-helpers`, `mig-shared-contracts`, `agentic-rankers`.
- Matched APIs: `WORD_WEIGHT`, `PASSAGE_SENTENCES`, `PASSAGE_OVERLAP`, `HIT_PASSAGES`, `_BOUNDARY`, `_TERMINATOR_SUFFIX`, `sentence_spans`, `_passages`, `_fingerprint`, `EvidenceCorpus`, `_unique_rows`, `build_evidence_corpus`, `retrieve_evidence`.
- Unmatched symbols: none.

## `haneen_phase1_extension.py`
- APIs inventoried: 11; exact API-name matches: 9; unmatched names: 2.
- Notebook sections: `mig-project-helpers`, `notebook-migration-safety-policy`.
- Matched APIs: `SOURCE_FILES`, `RELEVANCE`, `SOURCE_DIR`, `ARAFACTS_DIR`, `ARAFACTS_SOURCE_SHA256`, `ARAFACTS_RAW_SHA256`, `ARAFACTS_REPAIRED_SHA256`, `write_once`, `source_lookup`.
- Unmatched symbols: `ROOT`, `REVISION`.

## `haneen_phase1_validation.py`
- APIs inventoried: 16; exact API-name matches: 15; unmatched names: 1.
- Notebook sections: `mig-project-helpers`, `mig-retrieval-evaluation`, `validation-retrieval-metrics`.
- Matched APIs: `TASKS`, `SPLITS`, `REQUIRED_FIELDS`, `EXPECTED_QUALITY`, `EXPECTED_MAPPINGS`, `valid_text`, `text_key`, `contains_language_letter`, `sha256`, `load_jsonl`, `duplicate_count`, `preprocessing_checks`, `dataset_info`, `leakage_checks`, `run_validation`.
- Unmatched symbols: `read_preprocessor`.

## `multi_agent_contracts.py`
- APIs inventoried: 21; exact API-name matches: 21; unmatched names: 0.
- Notebook sections: `mig-shared-contracts`, `phase-a-evidence-api`, `agentic-supervisor`, `agentic-report`.
- Matched APIs: `NOTEBOOK`, `CHECKPOINT_A`, `text_hash`, `Partition`, `Span`, `SourceReference`, `SourceFamily`, `Document`, `EvidencePassage`, `RetrievalHit`, `RetrievalResult`, `SourceAttribution`, `RetrievedEvidence`, `JanaOutput`, `ContextRule`, `ScopeRelation`, `Citation`, `Presentation`, `ScopeRelationEvidence`, `ContextComparison`, `ContextFinding`.
- Unmatched symbols: none.

## `passage_input.py`
- APIs inventoried: 25; exact API-name matches: 25; unmatched names: 0.
- Notebook sections: `notebook-migration-passage-input`, `haneen-stance-handoff`.
- Matched APIs: `WHOLE_ARTICLE`, `BEST_CHUNK`, `CHUNKS`, `CORPUS_PASSAGE`, `DEFAULT_HYPOTHESIS_TEMPLATE`, `DEFAULT_LIMITS`, `DEFAULT_WINDOW`, `DEFAULT_STRIDE`, `_ARABIC_MARKS`, `_WORD`, `_STOPWORDS`, `_partition_value`, `assert_train_only`, `claim_terms`, `token_windows`, `score_chunks`, `best_chunk`, `select_corpus_passage`, `build_premises`, `count_pair_tokens`, `encode_rows`, `_quantile`, `audit_lengths`, `build_training_inputs`, `maxpool_prompt_scores`.
- Unmatched symbols: none.

## `safety_policy.py`
- APIs inventoried: 28; exact API-name matches: 28; unmatched names: 0.
- Notebook sections: `notebook-migration-safety-policy`, `mig-project-helpers`, `mig-speech-pipeline`, `agentic-registry`, `agentic-rankers`, `agentic-supervisor`.
- Matched APIs: `PROJECT_ROOT`, `POLICY_VERSION`, `POLICY_DIR`, `AUTHORIZATION_REGISTRY`, `LOCK_DIR`, `SOURCE_FILES`, `ARTIFACT_HASHES`, `AUTHORIZABLE_MODES`, `AUTHORIZATION_DATA_SCOPES`, `REGISTRY_SCHEMA_VERSION`, `ALLOWED_DECISIONS`, `_AUGMENTATION_FIELDS`, `_RUN_ID_RE`, `_OPERATION_ID_RE`, `_ACTIVE_AUTHORIZATION`, `SafetyViolation`, `_sha256`, `_parse_utc`, `SafetyPolicy`, `deny_test_access`, `deny_unverified_augmentation`, `_DEFAULT_POLICY`, `load_primary_rows`, `load_membership_rows`, `validate_primary_rows`, `authorized_run`, `require_authorized_context`, `authorized_entrypoint`.
- Unmatched symbols: none.

## `user_report.py`
- APIs inventoried: 4; exact API-name matches: 4; unmatched names: 0.
- Notebook sections: `notebook-migration-user-report`, `agentic-report`.
- Matched APIs: `VERDICT_LABELS`, `build_report`, `to_json`, `to_markdown`.
- Unmatched symbols: none.

## `verdict_layer.py`
- APIs inventoried: 13; exact API-name matches: 13; unmatched names: 0.
- Notebook sections: `notebook-migration-verdict-layer`, `agentic-report`, `agentic-supervisor`.
- Matched APIs: `REPO_LABEL_EQUIVALENT`, `STANCE_LABELS`, `DEFAULT_CONFIG`, `_as_float`, `_lower_map`, `stance_scores`, `nli_terms`, `evidence_ref`, `_citation_for`, `_direction`, `decide_verdict`, `attach_verdict`, `_main`.
- Unmatched symbols: none.

## Explicit non-migrations and limits

- `haneen_phase1_validation.read_preprocessor` is not a notebook API. The migrated corpus builder uses `preprocess_arabic_text` directly, avoiding the legacy helper that extracts code and calls `exec`; the public helper itself is not preserved in the notebook.
- `ROOT` and `REVISION` are path/revision context constants not copied under those names; they are not callable pipeline behavior.
- `eval_arafacts.py`, `haneen_recover_arafacts.py`, `notebook_source.py`, CLI scripts, and 13 `results\...` utilities remain support/evidence tools, not pipeline code migrated into the notebook.
- Misleading-context detection is not implemented: the agent report explicitly states context integrity is not assessed because no original-presentation comparison exists. This required Verdict Layer behavior remains an unresolved gap.
- No notebook execution or scientific/runtime equivalence check was performed.
