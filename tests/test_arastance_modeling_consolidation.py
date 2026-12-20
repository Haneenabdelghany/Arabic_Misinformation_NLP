"""Static checks for the one-run AraStance notebook workflow."""

import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from notebook_test_support import NOTEBOOK, ROOT


class AraStanceModelingConsolidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        cls.sources = {cell["id"]: "".join(cell["source"]) for cell in cls.cells}

    def test_only_full_data_standard_training_is_executable(self):
        callers = []
        for cell in self.cells:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse(self.sources[cell["id"]], filename=cell["id"])
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id == "full_data_run_experiment":
                        callers.append(cell["id"])
        self.assertEqual(callers, ["haneen-full-data-run-standard"])
        self.assertIn(
            "full_train_rows = list(stance_train_original)",
            self.sources["haneen-full-data-audit"],
        )
        self.assertIn(
            "set(seen) == set(full_train_source_rows)",
            self.sources["haneen-full-data-trainer"],
        )

    def test_selection_and_handoff_use_only_the_primary_checkpoint(self):
        order = [cell["id"] for cell in self.cells]
        required = (
            "haneen-stance-handoff",
            "runtime-orchestrator",
            "haneen-stance-live-demo",
            "mig-retrieval-evaluation",
            "haneen-stance-prepare",
            "haneen-full-data-audit",
            "haneen-full-data-tokenization",
            "haneen-full-data-trainer",
            "haneen-full-data-run-standard",
            "haneen-full-data-select-and-plot",
            "haneen-full-data-comparison-and-test",
        )
        self.assertEqual([order.index(cell_id) for cell_id in required],
                         sorted(order.index(cell_id) for cell_id in required))
        selection = ast.parse(self.sources["haneen-full-data-select-and-plot"])
        experiments = next(
            node.value for node in ast.walk(selection)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "experiment_names"
                    for target in node.targets)
        )
        self.assertEqual(ast.literal_eval(experiments), ["standard_cross_entropy"])
        handoff = self.sources["haneen-stance-handoff"]
        self.assertIn("load_haneen_runtime()", handoff)
        self.assertIn("STANCE_DEPLOYMENT_POINTER", handoff)
        self.assertNotIn("stance_tuned", handoff)
        self.assertNotIn("stance_best", handoff)
        demo = self.sources["haneen-stance-live-demo"]
        self.assertIn("if RUN_RUNTIME_DEMO:", demo)
        self.assertNotIn("stance_comparison", demo)
        self.assertNotIn("full_validation_rows", demo)

    def test_historical_outputs_remain_and_training_calls_are_archived(self):
        by_id = {cell["id"]: cell for cell in self.cells}
        for cell_id in (
            "haneen-stance-train",
            "haneen-stance-extended-train",
            "haneen-full-data-run-weighted",
            "haneen-full-data-run-scheduled",
            "ed8be2cc",
        ):
            self.assertTrue(self.sources[cell_id].startswith("# HISTORICAL DISABLED:"))
            self.assertEqual(ast.parse(self.sources[cell_id]).body, [])
        self.assertTrue(by_id["haneen-stance-train"]["outputs"])
        self.assertTrue(by_id["haneen-stance-extended-train"]["outputs"])
        self.assertTrue(by_id["haneen-full-data-run-weighted"]["outputs"])
        self.assertTrue(by_id["haneen-full-data-run-standard-history"]["outputs"])

    def test_expensive_paths_are_opt_in_by_default(self):
        config = ast.parse(self.sources["020bb03e"])
        flags = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in config.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id.startswith("RUN_")
        }
        self.assertTrue(flags)
        self.assertTrue(all(value is False for value in flags.values()))
        self.assertIn("if RUN_APPROVED_TRAINING:", self.sources["haneen-full-data-run-standard"])
        self.assertIn("if RUN_FINAL_TEST_EVALUATION:", self.sources["haneen-full-data-comparison-and-test"])

    def test_deployment_loader_checks_selected_artifacts_and_split_identity(self):
        namespace = ModuleType("_deployment_manifest_test")
        namespace.PROJECT_ROOT = ROOT
        namespace.CHECKPOINT_A = "local-pinned-nli"
        source = self.sources["haneen-stance-handoff"]
        exec(compile(source, "haneen-stance-handoff", "exec"), vars(namespace))

        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            namespace.PROJECT_ROOT = project
            run = project / "results" / "fixture-run" / "standard_cross_entropy"
            checkpoint = run / "best_checkpoint"
            checkpoint.mkdir(parents=True)
            source_manifest = {
                "labels": ["Agree", "Disagree", "Discuss", "Unrelated"],
                "train_count": 2848,
                "train_source_rows_sha256": "a" * 64,
                "validation_count": 111,
                "validation_source_rows_sha256": "b" * 64,
                "test_accessed": True,
            }
            experiment = {
                "name": "standard_cross_entropy",
                "loss": "standard cross-entropy",
                "selected_checkpoint_metric": "eligible Development macro F1",
                "training_rows": 2848,
                "validation_rows": 111,
                "test_used": False,
                "comparison_used": False,
                "training_source_rows_sha256": "a" * 64,
                "validation_source_rows_sha256": "b" * 64,
                "best_epoch": 1,
                "best_validation_macro_f1_pct": 50.0,
                "completed_epochs": 1,
                "revision": "pinned",
            }
            history = [{"epoch": 1, "validation_macro_f1_pct": 50.0}]
            model_config = {
                "architectures": ["DebertaV2ForSequenceClassification"],
                "model_type": "deberta-v2",
                "id2label": {
                    "0": "entailment", "1": "neutral", "2": "contradiction",
                },
            }
            files = {
                run / "experiment.json": experiment,
                run.parent / "run_manifest.json": source_manifest,
                run / "epoch_history.json": history,
                checkpoint / "config.json": model_config,
            }
            for path, value in files.items():
                path.write_text(json.dumps(value), encoding="utf-8")
            (checkpoint / "model.safetensors").write_bytes(b"fixture weights")
            (checkpoint / "tokenizer.json").write_text("{}", encoding="utf-8")

            sha = namespace._sha256_file
            stable_source_digest = namespace._source_integrity_sha256(source_manifest)
            record = {
                "schema_version": 1,
                "task": "AraStance original four-way article-to-claim stance",
                "labels": source_manifest["labels"],
                "run_path": run.relative_to(project).as_posix(),
                "checkpoint_path": checkpoint.relative_to(project).as_posix(),
                "selection_metric": "eligible Development macro F1",
                "best_epoch": 1,
                "completed_epochs": 1,
                "validation_macro_f1_pct": 50.0,
                "train_rows": 2848,
                "validation_rows": 111,
                "train_source_rows_sha256": "a" * 64,
                "validation_source_rows_sha256": "b" * 64,
                "test_used": False,
                "selection_frozen_before_test": True,
                "source_integrity_sha256": stable_source_digest,
                "experiment_sha256": sha(run / "experiment.json"),
                "history_sha256": sha(run / "epoch_history.json"),
                "checkpoint_config_sha256": sha(checkpoint / "config.json"),
                "weights_sha256": sha(checkpoint / "model.safetensors"),
                "tokenizer_sha256": sha(checkpoint / "tokenizer.json"),
            }
            pointer = project / "deployment.json"
            pointer.write_text(json.dumps(record), encoding="utf-8")
            validated = namespace.load_stance_deployment_record(pointer)
            self.assertEqual(validated["best_epoch"], 1)
            self.assertEqual(validated["_checkpoint_path"], checkpoint.resolve())
            self.assertTrue(validated["selection_frozen_before_test"])

            (checkpoint / "model.safetensors").write_bytes(b"changed weights")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                namespace.load_stance_deployment_record(pointer)

    def test_haneen_runtime_caches_models_and_rejects_checkpoint_switch(self):
        namespace = ModuleType("_deployment_runtime_test")
        namespace.PROJECT_ROOT = ROOT
        namespace.CHECKPOINT_A = "local-pinned-nli"
        namespace.HANEEN_DEVICE = "cpu"
        namespace.HANEEN_MAX_LENGTH = 256
        namespace._HANEEN_RUNTIME_CACHE = None
        labels = {0: "entailment", 1: "neutral", 2: "contradiction"}
        deployment = {
            "weights_sha256": "selected-checkpoint",
            "_checkpoint_path": ROOT / "checkpoint",
            "_experiment": {"revision": "pinned"},
            "_model_config": {"model_type": "deberta-v2"},
            "_id2label": {str(index): label for index, label in labels.items()},
        }
        source = self.sources["haneen-stance-handoff"]
        exec(compile(source, "haneen-stance-handoff", "exec"), vars(namespace))
        namespace.load_stance_deployment_record = Mock(return_value=deployment)

        class FakeTokenizer:
            def __len__(self):
                return 10

        class FakeModel:
            def __init__(self):
                self.config = type("Config", (), {
                    "model_type": "deberta-v2",
                    "id2label": labels,
                    "vocab_size": 10,
                    "max_position_embeddings": 512,
                })()

            def to(self, device):
                return self

            def eval(self):
                return self

            def requires_grad_(self, enabled):
                return self

        model_loader = Mock(side_effect=[FakeModel(), FakeModel()])
        tokenizer_loader = Mock(return_value=FakeTokenizer())
        transformers = ModuleType("transformers")
        transformers.AutoModelForSequenceClassification = type(
            "AutoModelForSequenceClassification", (), {
                "from_pretrained": model_loader,
            },
        )
        transformers.AutoTokenizer = type(
            "AutoTokenizer", (), {"from_pretrained": tokenizer_loader},
        )

        with patch.dict("sys.modules", {"transformers": transformers}):
            first = namespace.load_haneen_runtime()
            second = namespace.load_haneen_runtime()

        self.assertIs(first, second)
        self.assertEqual(model_loader.call_count, 2)
        self.assertEqual(tokenizer_loader.call_count, 1)
        namespace.load_stance_deployment_record.return_value = {
            **deployment, "weights_sha256": "different-checkpoint",
        }
        with self.assertRaisesRegex(RuntimeError, "restart the kernel"):
            namespace.load_haneen_runtime()


if __name__ == "__main__":
    unittest.main()
