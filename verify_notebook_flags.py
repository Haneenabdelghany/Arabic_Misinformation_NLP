"""Verify that a notebook is fail-closed before any overnight execution."""

import ast
import re
import sys
from pathlib import Path

from notebook_source import read_notebook_sources


TEST_CELL = "haneen-full-data-comparison-and-test"
AUGMENTATION_CELL = "overnight-augmentation"


def main(argv):
    if len(argv) != 2:
        print("usage: python verify_notebook_flags.py NOTEBOOK.ipynb", file=sys.stderr)
        return 2
    cells = [
        cell for cell in read_notebook_sources(Path(argv[1]))
        if cell.cell_type == "code"
    ]
    sources = {cell.cell_id: cell.source for cell in cells if cell.cell_id}
    helper = sources.get("mig-project-helpers", "")
    test_source = sources.get(TEST_CELL, "")
    trainer = sources.get("haneen-full-data-trainer", "")
    augmentation = sources.get(AUGMENTATION_CELL)
    lookup_tree = ast.parse(helper) if helper else None
    lookup_functions = [
        node for node in ast.walk(lookup_tree) if isinstance(node, ast.FunctionDef)
        and node.name == "source_lookup"
    ] if lookup_tree else []
    lookup = lookup_functions[0] if len(lookup_functions) == 1 else None
    lookup_imports_central = bool(lookup) and any(
        isinstance(node, ast.ImportFrom)
        and node.module == "haneen_phase1_extension"
        and any(alias.name == "source_lookup" for alias in node.names)
        for node in ast.walk(lookup)
    )
    lookup_has_raw_reads = bool(lookup) and any(
        isinstance(node, ast.Call)
        and ast.unparse(node.func).split(".")[-1] in {
            "DictReader", "open", "read_bytes", "read_csv", "read_text", "sha256",
        }
        for node in ast.walk(lookup)
    )
    lookup_denies_test = bool(lookup) and any(
        isinstance(node, ast.Call)
        and ast.unparse(node.func).split(".")[-1] == "deny_test_access"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "legacy source lookup"
        for node in ast.walk(lookup)
    )
    checks = {
        "no enabled RUN_* flag": not any(
            re.search(r"^\s*RUN_[A-Z0-9_]+\s*=\s*True\b", source, re.MULTILINE)
            for source in sources.values()
        ),
        "source lookup has no Test file mapping": (
            "arastance_test.csv" not in helper
            and lookup_denies_test
        ),
        "retrieval source lookup uses central approved membership": (
            lookup_imports_central and not lookup_has_raw_reads
        ),
        "Test evaluation cell is fail-closed": (
            test_source.startswith(
                "from safety_policy import deny_test_access\n"
                "deny_test_access("
            )
        ),
        "model trainer requires central authorization": (
            '@authorized_entrypoint("MODEL_TRAINING"' in trainer
            and "validate_primary_rows" in trainer
        ),
        "augmentation is denied when present": (
            augmentation is None
            or augmentation.startswith(
                "from safety_policy import deny_unverified_augmentation\n"
                "deny_unverified_augmentation("
            )
        ),
    }
    for label, passed in checks.items():
        print("  [%s] %s" % ("OK" if passed else "FAIL", label))
    failed = [label for label, passed in checks.items() if not passed]
    if failed:
        print("FAILED: %s" % ", ".join(failed))
        return 1
    print("notebook safety controls OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
