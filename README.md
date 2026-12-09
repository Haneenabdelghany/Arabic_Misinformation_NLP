# Arabic Misinformation Detection and Evidence Retrieval

Research code for Arabic claim processing, supplied-document verification,
speech input, and context analysis. The notebook and historical reports are
research artifacts, not a finished production fact-checking system.

**Review gate:** external TA Human Review is pending. Do not relabel data,
create final splits, train on unapproved review labels, or report final
evaluation results before that review is returned and assessed.

**Publication limitation:** some original artifacts contain a withheld
private invitation, and review submissions and internal mappings are not
intended for distribution. These files are excluded from Git, without changing
their contents, and are preserved in the owner's local snapshot and backup.
Consequently, a Git checkout alone is **not the complete dataset handoff**.
See [research workflows](docs/research_workflows.md#protected-local-artifacts)
for the affected paths and secure-transfer requirement.

## Project map

| Path | Purpose |
|---|---|
| `Data_and_Speech_Pipeline_Reorganized.ipynb` | Integrated data, speech, context, review, and Input & Data Agent workflow; saved outputs are historical. |
| `haneen_phase1_validation.py` | Dataset, label, relationship, preprocessing, and leakage checks. |
| `haneen_phase1_extension.py` | Testable provenance and Human Review workflow helpers. |
| `haneen_recover_arafacts.py` | Checksum-guarded source reconstruction; do not run it as part of routine validation. |
| `data\raw`, `data\recovered`, `data\processed`, `data\splits` | Source, provenance, derived artifacts, and existing split assignments. Some protected files are local-only. |
| `data\annotations`, `Human_Review_Package.zip` | Existing review material; do not submit or rebuild reviews during setup. |
| `audio\fleurs_ar_eg`, `results`, `reports` | Existing audio fixtures, results, and dated historical evidence. |
| `tests` | Independent dataset and Human Review unit tests. |

The reorganized notebook replaces the original filename. It separates imports,
configuration, and research sections while retaining historical outputs.
See [the refactoring report](NOTEBOOK_REFACTORING_REPORT.md) and
[research workflows](docs/research_workflows.md) for limitations, provenance,
taxonomy, and safe execution guidance.

## Environment and validation

The tested environment is Windows x86-64 with Python 3.12. To create a new
environment on another machine, from the project directory:

```powershell
py -3.12 -m venv .venv-py312
.\.venv-py312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-py312\Scripts\python.exe -m pip check
.\.venv-py312\Scripts\python.exe -m ipykernel install --user --name arabic-misinformation-py312 --display-name "Python 3.12 (Arabic misinformation)"
```

In Jupyter, select **Python 3.12 (Arabic misinformation)**. The existing
environment can instead be selected directly at
`.venv-py312\Scripts\python.exe`. Do not recreate an environment that already
contains work you need. The tested CUDA DLL setup and platform-specific
limitations are in the
[Python 3.12 compatibility report](reports/python312_dependency_compatibility_report.md).
The notebook's existing ASR configuration defaults to CPU; GPU use is not
implied by installing CUDA-enabled packages.

Run the independent tests and the read-only validation from the project root:

```powershell
.\.venv-py312\Scripts\python.exe -m unittest discover -s tests -p "test_haneen_phase1*.py" -v
.\.venv-py312\Scripts\python.exe -c "from haneen_phase1_validation import run_validation; import json; print(json.dumps(run_validation(save=False)['checks'], indent=2))"
```

The full local snapshot is needed to reproduce all file-inventory and
original-text checks. Do not run the entire notebook blindly: cells download
data, write exports or reviews, initialize models, or perform evaluations.
Existing reports describe the files and environment at their original dates;
they are not automatically refreshed results.

## Scientific scope and licenses

The document-verification exports use three document-scoped, stance-derived
labels: `SUPPORTED`, `REFUTED`, and `INSUFFICIENT_EVIDENCE`. They are weak
supervision, not independently established claim truth. The context layer
also produces `MISLEADING_CONTEXT` as an analytical outcome; it is **not**
an independently annotated supervised training class. Stance, factual
verification, and context integrity remain distinct.

AraStance is attributed under CC BY 4.0; AraFacts is attributed under CC
BY-NC 4.0 and is noncommercial only. See
[dataset attribution](data/DATASET_ATTRIBUTION.md) and
[recovery provenance](data/recovered/RECOVERY_PROVENANCE.md). The existing
FLEURS `ar_eg` audio fixtures come from the
[Google FLEURS dataset](https://huggingface.co/datasets/google/fleurs) under
CC BY 4.0; the audio manifest records the pinned revision and sampling method.
No project-wide software license is asserted here.