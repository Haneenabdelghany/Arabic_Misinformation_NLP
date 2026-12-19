"""Targeted integration checks for the annotated notebook; no model or Test reads."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from notebook_test_support import CORE_CELLS, ROOT, sources


NOTEBOOK = ROOT / "Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb"
LABELS = ("Agree", "Disagree", "Discuss", "Unrelated")
NLI_LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}


class NotebookRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = sources(NOTEBOOK)

    def load(self, *cell_ids):
        namespace = ModuleType("_annotated_runtime_fixture")
        sys.modules[namespace.__name__] = namespace
        try:
            for cid in (*CORE_CELLS, *cell_ids):
                exec(compile(self.sources[cid], cid, "exec"), vars(namespace))
        finally:
            del sys.modules[namespace.__name__]
        return namespace

    def test_deployed_models_reused_and_stale_pointer_or_artifacts_refused(self):
        ns = self.load("haneen-stance-handoff", "stance-deployment-publication")
        with tempfile.TemporaryDirectory() as directory:
            root = ns.PROJECT_ROOT = Path(directory)
            run = root / "results" / "example" / "standard_cross_entropy"
            checkpoint = run / "best_checkpoint"
            checkpoint.mkdir(parents=True)
            pointer = ns.STANCE_DEPLOYMENT_POINTER = root / "results" / "haneen_stance_deployment.json"
            source_manifest = {
                "labels": list(LABELS), "train_count": 2848, "validation_count": 111,
                "train_source_rows_sha256": "a" * 64, "validation_source_rows_sha256": "b" * 64,
            }
            config = {
                "name": "standard_cross_entropy", "loss": "standard cross-entropy",
                "training_rows": 2848, "validation_rows": 111,
                "training_source_rows_sha256": "a" * 64, "validation_source_rows_sha256": "b" * 64,
                "test_used": False, "comparison_used": False,
                "selected_checkpoint_metric": "eligible Development macro F1",
                "best_epoch": 1, "best_validation_macro_f1_pct": 50.0, "completed_epochs": 2,
                "base_checkpoint": ns.CHECKPOINT_A, "revision": ns.CHECKPOINT_A_REVISION,
                "stopping_reason": "maximum epoch budget", "training_seconds": 1.0,
            }
            history = [{"epoch": 1, "validation_macro_f1_pct": 50.0},
                       {"epoch": 2, "validation_macro_f1_pct": 49.0}]
            config_path = run / "experiment.json"
            for path, value in (
                (run.parent / "run_manifest.json", source_manifest), (config_path, config),
                (run / "epoch_history.json", history), (checkpoint / "config.json", {
                    "model_type": "deberta-v2", "id2label": NLI_LABELS,
                    "architectures": ["DebertaV2ForSequenceClassification"],
                }), (checkpoint / "tokenizer.json", {}), (checkpoint / "tokenizer_config.json", {}),
            ):
                path.write_text(json.dumps(value), encoding="utf-8")
            weights = checkpoint / "model.safetensors"
            weights.write_bytes(b"fixture")
            pointer.write_bytes(b"prior pointer")
            publish = ns.write_stance_deployment_record
            for changes, error in (
                ({"stopping_reason": None}, "did not finish"),
                ({"best_epoch": 2, "best_validation_macro_f1_pct": 49.0}, "saved best epoch"),
            ):
                interrupted = {**config, **changes}
                config_path.write_text(json.dumps(interrupted), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    publish(selected_run=run, checkpoint=checkpoint, config=interrupted,
                            metrics={"macro_f1": interrupted["best_validation_macro_f1_pct"] / 100})
                self.assertEqual(pointer.read_bytes(), b"prior pointer")
            config_path.write_text(json.dumps(config), encoding="utf-8")
            publish(selected_run=run, checkpoint=checkpoint, config=config, metrics={"macro_f1": 0.5})
            self.assertTrue((pointer.parent / "stance_deployments" /
                             "example--standard_cross_entropy.json").is_file())

            model = Mock()
            model.to.return_value.eval.return_value = model
            model.config = SimpleNamespace(
                model_type="deberta-v2", id2label=NLI_LABELS, vocab_size=8,
                max_position_embeddings=512,
            )
            model_loader = Mock(return_value=model)
            tokenizer_loader = Mock(return_value=range(8))
            transformers = SimpleNamespace(
                AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=model_loader),
                AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_loader),
            )
            ns._sha256_file = Mock(wraps=ns._sha256_file)
            ns.stance_best = Mock(side_effect=AssertionError("historical model must not be used"))
            with patch.dict("sys.modules", {"transformers": transformers}):
                loaded = ns.load_haneen_runtime()
                self.assertEqual(ns._sha256_file.call_count, 6)
                self.assertIs(ns.load_haneen_runtime(), loaded)
                self.assertEqual(ns._sha256_file.call_count, 6)
                self.assertEqual(model_loader.call_count, 2)
                model_loader.assert_any_call(checkpoint, local_files_only=True, use_safetensors=True)
                tokenizer_loader.assert_called_once_with(checkpoint, local_files_only=True)
                payload = pointer.read_bytes()
                pointer.write_bytes(payload + b"\n")
                with self.assertRaisesRegex(RuntimeError, "restart the kernel"):
                    ns.load_haneen_runtime()
                pointer.write_bytes(payload)
                weights.write_bytes(b"changed weights")
                with self.assertRaisesRegex(RuntimeError, "restart the kernel"):
                    ns.load_haneen_runtime()
                self.assertEqual(model_loader.call_count, 2)

    def test_rank_reuses_fitted_matrices_with_identical_order_and_scores(self):
        ns = self.load("phase-a-evidence-api")
        partition = ns.Partition.VALIDATION
        docs = []
        for i, text in enumerate(("alpha beta. beta gamma.", "gamma. alpha beta.", "other.")):
            ref = ns.SourceReference(str(i), str(i), partition, str(i), "fixture",
                                     "fixture", hashlib.sha256(text.encode()).hexdigest(), i + 2)
            docs.append(ns.Document(text, (ref,)))
        corpus = ns.EvidenceCorpus(partition, docs, str.lower)
        all_candidates = {d.id for d in docs}
        with patch("sklearn.feature_extraction.text.TfidfVectorizer.fit_transform",
                   side_effect=AssertionError("do not refit on queries")):
            for query in ("alpha beta", "", "zzz"):
                self.assertEqual(corpus.rank(query, 2), corpus.rank(query, 2, all_candidates))
            self.assertEqual(corpus.rank("alpha beta", 2, set()).status, "NO_LEXICAL_MATCH")
            with self.assertRaisesRegex(ValueError, "outside the corpus"):
                corpus.rank("alpha beta", 2, {"unknown"})

    def test_runtime_corpus_excludes_upstream_test_without_opening_it(self):
        ns = self.load("phase-a-evidence-api")
        original_open = Path.open

        def without_test(path, *args, **kwargs):
            if path.name in {"arastance_test.csv", "document_relevance_test.jsonl"}:
                self.fail(f"Attempted to open protected Test file: {path.name}")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", without_test):
            corpus = ns.build_evidence_corpus(ROOT, ns.Partition.VALIDATION)
            with self.assertRaises(PermissionError):
                ns.build_evidence_corpus(ROOT, ns.Partition.TEST)
        sources_by_split = Counter(r.source_split for d in corpus.documents for r in d.sources)
        self.assertEqual(sources_by_split, {"train": 276, "validation": 34})
        self.assertIn(NOTEBOOK.name, dict(corpus.input_hashes))
        self.assertNotIn("Data_and_Speech_Pipeline_Reorganized.ipynb", dict(corpus.input_hashes))

    def test_confirmed_audio_resumes_without_run_input_again(self):
        ns = self.load("runtime-orchestrator")
        corpus = SimpleNamespace(partition=ns.Partition.VALIDATION)
        pending = {"status": "NEEDS_CONFIRMATION", "reason": "Confirm transcript."}
        ns.run_input_agent_v3 = Mock(return_value=pending)
        ns.confirm_audio_claim = Mock(return_value={"status": "READY", "claim": "corrected"})
        retrieval = SimpleNamespace(status="MATCHED")
        ns.retrieve_evidence = Mock(return_value=retrieval)
        ns.haneen_notebook_analysis = Mock(return_value={"abstained": True, "explanation": "Limited."})
        with self.assertRaisesRegex(ValueError, "Test corpus"):
            ns.run_notebook_verification("claim.wav", SimpleNamespace(partition=ns.Partition.TEST))
        ns.run_input_agent_v3.assert_not_called()
        self.assertIs(ns.run_notebook_verification("claim.wav", corpus)["shaza_message"], pending)
        ns.retrieve_evidence.assert_not_called()
        report = ns.resume_notebook_verification(pending, "corrected", corpus)
        self.assertEqual(report["jana_status"], "MATCHED")
        ns.run_input_agent_v3.assert_called_once_with("claim.wav")
        ns.retrieve_evidence.assert_called_once_with(corpus, "corrected", top_k=2)
        ns.haneen_notebook_analysis.assert_called_once_with("corrected", "corrected", retrieval)
