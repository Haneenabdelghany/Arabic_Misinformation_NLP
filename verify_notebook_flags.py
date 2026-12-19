"""Check that the shipped notebook carries the overnight configuration.

Used by Run-Overnight.ps1 after the notebook is copied into the worktree.

Cells are found by content, not by index, because the overnight build inserts
cells (augmentation, threshold calibration, the Test statement) and any index
written down here would silently point at the wrong cell after an edit.

Usage:  python verify_notebook_flags.py PATH_TO_NOTEBOOK
Exit code: 0 when every check passes, 1 otherwise (the failures are printed).
"""

import json
import sys

# marker -> what a cell that contains this marker must also contain
CELL_CHECKS = [
    ("RUN_FINAL_TEST_EVALUATION", ["RUN_APPROVED_TRAINING = True",
                                   "RUN_APPROVED_SELECTION = True",
                                   "RUN_FINAL_TEST_EVALUATION = True",
                                   "RUN_TRAIN_AUGMENTATION = True",
                                   "RUN_THRESHOLD_CALIBRATION = True",
                                   "RUN_BOOTSTRAP_CI = True",
                                   "RUN_BOOTSTRAP_RESAMPLES = 1000",
                                   "RUN_RUNTIME_DEMO = False",
                                   "RUN_EMBEDDING_ARM = True"]),
    ("RUN_RETRIEVAL_COMPARISON", ["RUN_RETRIEVAL_COMPARISON = False"]),
    ("RUN_ONLINE_INTEGRATION_TEST", ["RUN_ONLINE_INTEGRATION_TEST = False",
                                     "RUN_AGENTIC_LIVE_DEMO = False",
                                     "RUN_ESCALATION_EVALUATION = False"]),
    ("HANEEN_MAX_LENGTH", ["HANEEN_MAX_LENGTH = 512"]),
    ("full_data_max_length", ["full_data_max_length = 512",
                              "full_data_batch_size = 8",
                              "build_training_inputs",
                              "full_train_fit_rows"]),
    ("'standard_cross_entropy', weighted=True", ["weighted=True, schedule=True, clip_norm=1.0"]),
    ("def full_augment_row", ["RUN_TRAIN_AUGMENTATION",
                              "stance_dev_original",
                              "augmented_from",
                              "train_augmentation"]),
    ("def full_apply_thresholds", ["thresholds_frozen.json",
                                   "development_bootstrap.json",
                                   "full_thresholds_frozen = True",
                                   "RUN_THRESHOLD_CALIBRATION"]),
    ("verdict_layer.attach_verdict", ["build_agentic_report"]),
    ("import verdict_layer", ["verdict_layer"]),
    ("supervisor_factual_verdict", ["Agentic scenario tests failed: "]),
    ("RUN_FINAL_TEST_EVALUATION:", ["assert full_thresholds_frozen",
                                    "full_frozen_thresholds",
                                    "augmented_train_rows_overlapping_test",
                                    "evaluated exactly once"]),
    ("preds_arafacts.jsonl", ["verdict_layer"]),
]


def cell_source(cell):
    return "".join(cell.get("source", []))


def find_cell(notebook, marker):
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        if marker in cell_source(cell):
            return cell_source(cell)
    return None


def main(argv):
    if len(argv) != 2:
        print("usage: python verify_notebook_flags.py NOTEBOOK.ipynb", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as handle:
        notebook = json.load(handle)

    checks = {}
    for marker, required in CELL_CHECKS:
        text = find_cell(notebook, marker)
        label = marker.strip()
        if text is None:
            checks["cell with %s exists" % label] = False
            continue
        for fragment in required:
            checks["%s: %s" % (label, fragment)] = fragment in text

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print("  [%s] %s" % ("OK" if ok else "FAIL", name))
    if failed:
        print("FAILED: %s" % ", ".join(failed))
        return 1
    print("notebook configuration OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
