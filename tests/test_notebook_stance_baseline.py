"""Fixture-only tests of the annotated notebook's pre/post experiment."""

import ast
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb"
LABELS = ("Agree", "Disagree", "Discuss", "Unrelated")


class FixtureModel(torch.nn.Module):
    def __init__(self, correct):
        super().__init__()
        self.deberta = torch.nn.Module()
        self.deberta.encoder = torch.nn.Module()
        self.deberta.encoder.layer = torch.nn.ModuleList([
            torch.nn.Linear(2, 2), torch.nn.Linear(2, 2),
        ])
        self.pooler = torch.nn.Linear(2, 2)
        self.classifier = torch.nn.Linear(2, 4)
        self.correct = correct


class StanceBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = json.loads(NOTEBOOK.read_bytes())["cells"]
        cls.sources = {cell["id"]: "".join(cell["source"]) for cell in cls.cells}

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        tokenizer = SimpleNamespace(backend_tokenizer=SimpleNamespace(to_str=lambda: "fixture"))
        rows = [
            {"source_row": f"validation:{i}", "id": str(i), "stance": label,
             "claim": f"claim {i}", "article": f"article {i}"}
            for i, label in enumerate(LABELS)
        ]
        self.ns = {
            "torch": torch, "Counter": Counter, "json": json, "hashlib": hashlib,
            "PROJECT_ROOT": self.root, "sha256": lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
            "time": time, "gc": gc, "pd": pd,
            "accuracy_score": accuracy_score, "confusion_matrix": confusion_matrix,
            "precision_recall_fscore_support": precision_recall_fscore_support,
            "stance_labels": LABELS, "stance_descriptions": LABELS,
            "stance_device": torch.device("cpu"), "stance_seed": 42,
            "stance_revision": "pinned-fixture", "CHECKPOINT_A": "local-fixture",
            "full_data_batch_size": 2, "full_data_max_length": 256,
            "full_data_use_bf16": False, "full_data_tokenizer": tokenizer,
            "full_data_entailment_index": 0, "full_data_other_indices": [1, 2],
            "full_validation_rows": rows, "full_validation_encoded": list(range(4)),
            "full_source_manifest": {"train_source_rows_sha256": "fixture-training"},
            "full_run_root": self.root, "stance_root": self.root,
        }
        exec(self.sources["haneen-stance-handoff"], self.ns)
        for cell_id in ("haneen-full-data-trainer", "haneen-full-data-baseline-tools"):
            tree = ast.parse(self.sources[cell_id])
            tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
            exec(compile(tree, cell_id, "exec"), self.ns)
        self.ns["full_data_pad_batch"] = lambda encoded_rows, tokenizer: encoded_rows

        def logits(model, inputs):
            scores = torch.zeros(len(inputs), 4)
            for position, row_index in enumerate(inputs):
                scores[position, row_index if model.correct else 0] = 4
            return scores

        self.ns["full_data_stance_logits"] = logits
        self.models = [FixtureModel(False), FixtureModel(True)]
        self.loader = Mock(side_effect=self.models)
        self.ns["AutoModelForSequenceClassification"] = SimpleNamespace(
            from_pretrained=self.loader)
        self.ns["AutoTokenizer"] = SimpleNamespace(
            from_pretrained=Mock(return_value=tokenizer))

    def test_cells_are_separate_and_only_one_training_call_remains(self):
        ids = [cell["id"] for cell in self.cells]
        required = [
            "haneen-full-data-trainer", "haneen-full-data-baseline-tools",
            "haneen-full-data-baseline", "haneen-full-data-run-standard",
            "haneen-full-data-select-and-plot", "haneen-full-data-pre-post-comparison",
        ]
        self.assertEqual(sorted(ids.index(cid) for cid in required),
                         [ids.index(cid) for cid in required])
        calls = []
        for index, cell in enumerate(self.cells):
            if cell["cell_type"] != "code":
                continue
            self.assertEqual(self.cells[index - 1]["cell_type"], "markdown")
            for node in ast.walk(ast.parse(self.sources[cell["id"]])):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id == "full_data_run_experiment":
                        calls.append(cell["id"])
        self.assertEqual(calls, ["haneen-full-data-run-standard"])

    def test_experiment_cells_do_not_skip_with_stale_kernel_flags(self):
        approvals = {
            "haneen-stance-prepare": "RUN_APPROVED_TRAINING",
            "haneen-full-data-audit": "RUN_APPROVED_TRAINING",
            "haneen-full-data-tokenization": "RUN_APPROVED_TRAINING",
            "haneen-full-data-baseline": "RUN_APPROVED_TRAINING",
            "haneen-full-data-run-standard": "RUN_APPROVED_TRAINING",
            "haneen-full-data-select-and-plot": "RUN_APPROVED_SELECTION",
            "haneen-full-data-pre-post-comparison": "RUN_APPROVED_SELECTION",
        }
        for cell_id, flag in approvals.items():
            with self.subTest(cell=cell_id):
                tree = ast.parse(self.sources[cell_id])
                approval, guard = tree.body[:2]
                self.assertIsInstance(approval, ast.Assign)
                self.assertIsInstance(guard, ast.If)
                branch = Mock()
                guard.body = [ast.Expr(ast.Call(ast.Name("branch", ast.Load()), [], []))]
                exec(compile(ast.fix_missing_locations(tree), cell_id, "exec"),
                     {flag: False, "branch": branch})
                branch.assert_called_once_with()

    def test_freezing_policy_matches_actual_parameters(self):
        model = FixtureModel(False)
        frozen = self.ns["full_data_configure_trainable"](model, fine_tune=False)
        self.assertEqual(frozen["trainable_parameters"], 0)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        tuned = self.ns["full_data_configure_trainable"](model, fine_tune=True)
        self.assertEqual(tuned["total_parameters"], frozen["total_parameters"])
        self.assertEqual(tuned["trainable_parameters"], 24)
        self.assertTrue(all(not p.requires_grad for p in model.deberta.encoder.layer[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.deberta.encoder.layer[-1].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.pooler.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.classifier.parameters()))

    def test_baseline_runs_inference_preserves_scores_and_refuses_overwrite(self):
        result = self.ns["full_data_run_baseline"]()
        self.assertEqual(result["metrics"]["accuracy"], 0.25)
        self.assertEqual(result["metrics"]["macro_f1"], 0.1)
        self.assertEqual(result["parameter_audit"]["trainable_parameters"], 0)
        self.assertEqual(result["predicted_class_distribution"], {"Agree": 4})
        self.assertEqual(len(result["predictions"]), 4)
        for prediction in result["predictions"]:
            self.assertEqual(set(prediction["stance_scores"]), set(LABELS))
            self.assertAlmostEqual(sum(prediction["stance_scores"].values()), 1, places=6)
        path = self.root / "pretrained_baseline" / "evaluation.json"
        saved = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.ns["full_data_run_baseline"]()
        self.assertEqual(saved, path.read_bytes())
        self.assertEqual(self.loader.call_count, 1)

    def test_protocol_rejects_changed_validation_content_and_encoding(self):
        self.ns["full_data_run_baseline"]()
        path = self.root / "pretrained_baseline" / "evaluation.json"
        self.ns["full_validation_rows"][0]["stance"] = "Discuss"
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.ns["full_data_load_baseline"](path)
        self.ns["full_validation_rows"][0]["stance"] = "Agree"
        self.ns["full_validation_encoded"].reverse()
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.ns["full_data_load_baseline"](path)

    def prepare_checkpoint(self):
        self.ns["full_data_run_baseline"]()
        directory = self.root / "standard_cross_entropy"
        checkpoint = directory / "best_checkpoint"
        checkpoint.mkdir(parents=True)
        (checkpoint / "model.safetensors").write_bytes(b"fixture checkpoint only")
        config = {
            "pre_fine_tuning_baseline_sha256": self.ns["_sha256_file"](
                self.root / "pretrained_baseline" / "evaluation.json"),
            "best_validation_macro_f1_pct": 100.0,
            "best_epoch": 1,
            "stopping_reason": "maximum epoch budget",
            "training_seconds": 1.0,
            "parameter_audit": {"fixture": True},
        }
        (directory / "experiment.json").write_text(json.dumps(config), encoding="utf-8")
        (directory / "epoch_history.json").write_text(json.dumps([{
            "epoch": 1, "train_accuracy_pct": 100, "validation_accuracy_pct": 100,
        }]), encoding="utf-8")

    def test_reloaded_comparison_reports_measured_improvement(self):
        self.prepare_checkpoint()
        result = self.ns["full_data_compare_checkpoint"]()
        self.assertTrue(result["validation_macro_f1_improved"])
        self.assertEqual(result["after"]["metrics"]["accuracy"], 1)
        self.assertEqual(result["after"]["metrics"]["macro_f1"], 1)
        self.assertEqual(result["before"]["protocol"], result["after"]["protocol"])
        self.assertEqual(result["per_class_deltas"]["Discuss"]["recall"], 1)
        self.assertEqual(self.loader.call_count, 2)
        self.assertTrue((self.root / "baseline_vs_finetuned" / "comparison.csv").is_file())
        self.assertTrue((self.root / "baseline_vs_finetuned" / "comparison.json").is_file())

    def test_regression_is_not_reported_as_improvement(self):
        self.models[0].correct = True
        self.prepare_checkpoint()
        self.models[1].correct = False
        path = self.root / "standard_cross_entropy" / "experiment.json"
        config = json.loads(path.read_bytes())
        config["best_validation_macro_f1_pct"] = 10.0
        path.write_text(json.dumps(config), encoding="utf-8")
        result = self.ns["full_data_compare_checkpoint"]()
        self.assertFalse(result["validation_macro_f1_improved"])
        self.assertLess(result["after"]["metrics"]["macro_f1"],
                        result["before"]["metrics"]["macro_f1"])
        self.assertIn("do not claim a gain", result["interpretation"])

    def test_comparison_rejects_modified_baseline_before_loading_checkpoint(self):
        self.prepare_checkpoint()
        path = self.root / "pretrained_baseline" / "evaluation.json"
        baseline = json.loads(path.read_bytes())
        baseline["inference_seconds"] += 1
        path.write_text(json.dumps(baseline), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "preserved pre-fine-tuning baseline"):
            self.ns["full_data_compare_checkpoint"]()
        self.assertEqual(self.loader.call_count, 1)

    def test_comparison_rejects_interrupted_run_before_loading_checkpoint(self):
        self.prepare_checkpoint()
        path = self.root / "standard_cross_entropy" / "experiment.json"
        config = json.loads(path.read_bytes())
        config["stopping_reason"] = None
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "did not finish"):
            self.ns["full_data_compare_checkpoint"]()
        self.assertEqual(self.loader.call_count, 1)

    def test_training_requires_a_completed_baseline(self):
        with self.assertRaises(FileNotFoundError):
            self.ns["full_data_run_experiment"]("standard_cross_entropy")
        self.assertFalse((self.root / "standard_cross_entropy").exists())
        self.loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
