# Static validation results

**Current validation:** static only. No notebook cell or Run All was executed; no test suite was rerun for the final K/L edits.

| Check | Result | Evidence |
|---|---|---|
| Notebook JSON | PASS | Parsed the authoritative `.ipynb` as JSON. |
| Cell IDs | PASS | 230 cells; 230 unique stable IDs. |
| Python syntax | PASS | 92/92 code cells parsed with `ast.parse`; zero syntax errors. |
| Code metadata and execution counts | PASS | Compared by cell ID to the pre-final-edit backup. |
| Saved outputs | PASS | Output fields compared by cell ID and unchanged; output contents were not displayed or hashed. |
| Required main section order | PASS | 12 main headings match the exact numbered order. |
| K.5 ownership/order | PASS | K.5 heading and code cell now sit under Module 03, after E5 dependencies. |
| K/L static API references | PASS | Added `Metrics`/`score_ranking`; removed undefined `CHECKPOINT_DIR`; K.2 imports `mean` explicitly. |
| Legacy all-split Test readers | PASS | Split loader and all-split validation/exploration paths fail closed before reading Test exports. |
| Notebook/model execution | NOT RUN | No cells, models, ASR, embeddings, training, inference, or evaluation were executed. |
| Test data access | NOT ACCESSED | Validation read only notebook JSON and audit metadata. |

A previous audit recorded 49 passing synthetic/mock tests in four suites (`test_notebook_only_migration.py`, `test_e5_adapter_and_report.py`, `test_verdict_layer.py`, `test_passage_input.py`). Those results predate the final K/L edits and are historical, not claimed as current regression coverage. No runtime or scientific validation is claimed.
