import json
import math
import unittest

import numpy as np

from e5_adapter import (
    E5Adapter,
    E5RetrievalConfig,
    FROZEN_E5_TRACK,
    FINETUNED_E5_TRACK,
)
from user_report import build_report, to_json, to_markdown


class MockE5Backend:
    def __init__(self):
        self.calls = []

    def encode(self, texts, kind):
        self.calls.append((tuple(texts), kind))
        vectors = []
        for text in texts:
            text = text.casefold()
            vectors.append([
                0.1 + (1.0 if "ادعاء" in text or "claim" in text else 0.0),
                0.1 + (1.0 if "معلومة" in text or "fact" in text else 0.0),
                0.1 + (1.0 if "عكس" in text or "contradict" in text else 0.0),
            ])
        return np.asarray(vectors, dtype=np.float32)

    def spec(self):
        return {"revision": "mock-revision"}


class E5AdapterTests(unittest.TestCase):
    def test_dual_track_configs_require_separate_checkpoint_metadata(self):
        frozen = E5RetrievalConfig(
            FROZEN_E5_TRACK,
            model_revision="mock-pinned-revision",
            checkpoint_id=None,
            frozen_parameters=True,
        )
        adapter = E5Adapter(MockE5Backend(), expected_dimension=3, config=frozen)
        ranked = adapter.rank("ادعاء معلومة", [{"text": "معلومة"}], top_k=1)
        self.assertEqual(ranked[0].model_track, FROZEN_E5_TRACK)
        self.assertEqual(ranked[0].model_revision, "mock-pinned-revision")

        with self.assertRaisesRegex(ValueError, "separate checkpoint"):
            E5RetrievalConfig(
                FINETUNED_E5_TRACK,
                model_revision="mock-pinned-revision",
                checkpoint_id=None,
                frozen_parameters=False,
            )

        finetuned = E5RetrievalConfig(
            FINETUNED_E5_TRACK,
            model_revision="mock-pinned-revision",
            checkpoint_id="checkpoints/finetuned_e5_improvement/mock",
            frozen_parameters=False,
        )
        finetuned_adapter = E5Adapter(MockE5Backend(), expected_dimension=3, config=finetuned)
        finetuned_ranked = finetuned_adapter.rank("ادعاء", [{"text": "معلومة"}], top_k=1)
        self.assertEqual(finetuned_ranked[0].model_track, FINETUNED_E5_TRACK)
        self.assertEqual(finetuned_ranked[0].checkpoint_id,
                         "checkpoints/finetuned_e5_improvement/mock")
    def test_query_passage_interfaces_and_dimension_validation(self):
        backend = MockE5Backend()
        adapter = E5Adapter(backend, expected_dimension=3)
        query = adapter.encode_query("ادعاء معلومة")
        passages = adapter.encode_passages(["معلومة إضافية", "نص عكس الادعاء"])
        self.assertEqual(query.shape, (1, 3))
        self.assertEqual(passages.shape, (2, 3))
        scores = adapter.similarity(query, passages)
        self.assertEqual(scores.shape, (1, 2))
        mismatch = E5Adapter(MockE5Backend(), expected_dimension=2)
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            mismatch.encode_query("ادعاء")

    def test_empty_invalid_and_failed_encoding_contracts(self):
        adapter = E5Adapter(MockE5Backend())
        self.assertEqual(adapter.encode_passages([]).shape, (0, 0))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            adapter.encode_query(" ")
        with self.assertRaisesRegex(ValueError, "kind"):
            adapter.encode_batch(["text"], "wrong")
        unavailable = E5Adapter()
        with self.assertRaisesRegex(RuntimeError, "no authorized"):
            unavailable.encode_query("claim")

    def test_synthetic_ranking_and_contradictory_evidence(self):
        adapter = E5Adapter(MockE5Backend(), expected_dimension=3)
        passages = [
            {"passage_id": "p1", "text": "معلومة داعمة", "source_url": "https://example.org/a"},
            {"passage_id": "p2", "text": "نص عكس الادعاء", "source_url": "https://example.org/b"},
            {"passage_id": "p3", "text": "نص غير مرتبط", "source_url": None},
        ]
        ranked = adapter.rank("ادعاء معلومة", passages, top_k=3)
        self.assertEqual([item.rank for item in ranked], [1, 2, 3])
        self.assertTrue(all(0.0 <= item.semantic_similarity <= 1.0 for item in ranked))
        self.assertTrue(any(item.source_url for item in ranked))
        self.assertIn("provenance", ranked[0].__dict__)

    def test_similarity_validation(self):
        adapter = E5Adapter(MockE5Backend())
        with self.assertRaisesRegex(ValueError, "dimensions do not match"):
            adapter.similarity(np.ones((1, 2)), np.ones((1, 3)))
        with self.assertRaisesRegex(ValueError, "zero vectors"):
            adapter.similarity(np.zeros((1, 3)), np.ones((1, 3)))


class ReportTests(unittest.TestCase):
    def test_json_markdown_and_arabic_unicode(self):
        report = build_report(
            claim="الصحة العامة تعتمد على المعلومة",
            input_type="text",
            language="ar",
            verdict="INSUFFICIENT_EVIDENCE",
            explanation="الأدلة المتاحة لا تكفي لاستنتاج النتيجة.",
            evidence=[{
                "source_name": "مصدر تجريبي",
                "source_url": "https://example.org/evidence",
                "passage": "نص تجريبي موحّد.",
                "semantic_similarity": 0.73,
                "retrieval_rank": 1,
                "relationship_to_claim": None,
            }],
            evidence_sufficiency="INSUFFICIENT",
            missing_context="سياق زمني غير متاح",
            retrieval_failures=["MOCK_RETRIEVAL_FAILURE"],
            unavailable_components=["E5_BACKEND"],
            abstention_reason="INSUFFICIENT_EVIDENCE",
            processing_summary=[
                {"stage": "input_validation", "status": "COMPLETED"},
                {"stage": "semantic_evidence_retrieval", "status": "FAILED",
                 "detail": "No authorized E5 backend"},
            ],
            retrieval_metadata={
                "model_track": "frozen_e5_baseline",
                "model_name": "intfloat/multilingual-e5-base",
                "model_revision": "mock-pinned-revision",
                "checkpoint_id": None,
                "retrieval_status": "BLOCKED_AUTHORIZATION",
            },
        )
        payload = json.loads(to_json(report))
        self.assertEqual(payload["final_assessment"]["verdict"], "INSUFFICIENT_EVIDENCE")
        markdown = to_markdown(report)
        self.assertIn("الصحة العامة", markdown)
        self.assertIn("INSUFFICIENT_EVIDENCE", markdown)
        self.assertIn("https://example.org/evidence", markdown)
        self.assertIn("MOCK_RETRIEVAL_FAILURE", markdown)

    def test_report_rejects_invalid_verdict_and_input(self):
        with self.assertRaisesRegex(ValueError, "Unsupported verdict"):
            build_report(claim="claim", input_type="text", verdict="TRUE",
                         explanation="none")
        with self.assertRaisesRegex(ValueError, "input_type"):
            build_report(claim="claim", input_type="image", verdict="INSUFFICIENT_EVIDENCE",
                         explanation="none")


if __name__ == "__main__":
    unittest.main()
