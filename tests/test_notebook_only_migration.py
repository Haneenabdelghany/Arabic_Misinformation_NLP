import ast
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Arabic_Misinformation_Agentic_Pipeline_overnight.ipynb"
FORBIDDEN = (
    "e5_adapter",
    "user_report",
    "safety_policy",
    "haneen_phase1_extension",
    "passage_input",
    "verdict_layer",
    "haneen_evidence_retrieval",
    "multi_agent_contracts",
)
REQUIRED_CELLS = {
    "notebook-migration-safety-policy",
    "notebook-migration-e5-adapter",
    "notebook-migration-passage-input",
    "notebook-migration-verdict-layer",
    "notebook-migration-user-report",
}


class NotebookOnlyMigrationTests(unittest.TestCase):
    def test_notebook_json_and_migration_cells(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        ids = [cell.get("id") for cell in notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(REQUIRED_CELLS.issubset(set(ids)))

    def test_no_active_project_import_in_notebook(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        for name in FORBIDDEN:
            self.assertNotIn(f"from {name} import", source)
            self.assertNotIn(f"import {name}", source)

    def test_authorization_registry_remains_empty(self):
        registry = json.loads((ROOT / "safety" / "authorization_registry.json").read_text(encoding="utf-8"))
        self.assertEqual(registry.get("active_authorizations"), [])

    def test_supervisor_and_registry_dispatch_require_authorization(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cells = {cell.get("id"): "".join(cell.get("source", [])) for cell in notebook["cells"]}
        supervisor = ast.parse(cells["agentic-supervisor"])
        registry = ast.parse(cells["agentic-registry"])
        run = next(
            node for node in ast.walk(supervisor)
            if isinstance(node, ast.FunctionDef) and node.name == "run"
            and any(isinstance(parent, ast.ClassDef) and parent.name == "AutonomousSupervisor"
                    and node in parent.body for parent in ast.walk(supervisor))
        )
        self.assertTrue(any("authorized_entrypoint" in ast.unparse(item) for item in run.decorator_list))
        tool_call = next(
            node for node in ast.walk(registry)
            if isinstance(node, ast.FunctionDef) and node.name == "call"
            and any(isinstance(parent, ast.ClassDef) and parent.name == "ToolRegistry"
                    and node in parent.body for parent in ast.walk(registry))
        )
        self.assertTrue(any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "require_authorized_context"
            for node in ast.walk(tool_call)
        ))


if __name__ == "__main__":
    unittest.main()
