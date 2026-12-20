"""Load selected notebook definitions, never dataset displays or model setup."""

import ast
import sys
from pathlib import Path
from types import ModuleType

from notebook_source import read_notebook_sources

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb"
CORE_CELLS = (
    "6b12eab6", "mig-shared-contracts", "mig-project-helpers", "mig-dataset-validation",
    "020bb03e", "29d17911", "fd870a67", "ba04fbf3",
)


def sources(path=NOTEBOOK):
    return {
        cell.cell_id: cell.source
        for cell in read_notebook_sources(path)
        if cell.cell_type == "code" and cell.cell_id
    }


def load_notebook(*cell_ids, functions_only=()):
    namespace = ModuleType("_notebook_test_runtime")
    cells = sources()
    previous = sys.modules.get(namespace.__name__)
    sys.modules[namespace.__name__] = namespace
    try:
        for cell_id in cell_ids:
            source = cells[cell_id]
            if cell_id in functions_only:
                tree = ast.parse(source)
                tree.body = [node for node in tree.body
                             if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
                source = tree
            exec(compile(source, f"{NOTEBOOK.name}:{cell_id}", "exec"), vars(namespace))
    finally:
        if previous is None:
            del sys.modules[namespace.__name__]
        else:
            sys.modules[namespace.__name__] = previous
    return namespace
