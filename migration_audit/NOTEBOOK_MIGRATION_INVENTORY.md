# Notebook Migration Inventory

## Inspected implementation modules

| Module | Responsibilities | Migration status | Replacement cell |
|---|---|---|---|
| `safety_policy.py` | Authorization, registry, scope, Test denial, membership, augmentation guards | Complete source migrated | `notebook-migration-safety-policy` |
| `e5_adapter.py` | Dual-track E5 config, encoding contract, similarity and ranking metadata | Complete source migrated | `notebook-migration-e5-adapter` |
| `passage_input.py` | Training passage/chunk and approved corpus guards | Complete source migrated | `notebook-migration-passage-input` |
| `verdict_layer.py` | Evidence direction, verdict, confidence, abstention | Complete source migrated | `notebook-migration-verdict-layer` |
| `user_report.py` | JSON/Markdown report and retrieval metadata | Complete source migrated | `notebook-migration-user-report` |
| `haneen_phase1_extension.py` | Source lookup, source hashes and membership handoff | Inline source lookup replacement added | `mig-project-helpers` |
| `haneen_evidence_retrieval.py` | Lexical evidence and provenance | Existing notebook evidence implementation retained | Evidence retrieval cells |
| `multi_agent_contracts.py` | Shared typed contracts | Existing notebook contracts retained | `mig-shared-contracts` |
| `haneen_phase1_validation.py` | Dataset validation helpers | Existing notebook validation cells retained | Data validation cells |
| `safety_policy.py` | External import dependencies removed | Remaining module retained as backup compatibility source, inactive in notebook |

## Migration scope

The notebook now has a single implementation source for the migrated E5 adapter, passage input guards, verdict logic, report generation, and security policy. External modules remain on disk only as historical compatibility/artifact sources; active notebook call paths do not import them.
