import math
import unittest

from test_haneen_evidence_retrieval import TRAIN, document, normalize, retrieval

EvidenceCorpus, Document = retrieval.EvidenceCorpus, retrieval.Document
build_judged_pools = retrieval.build_judged_pools
evaluate_judged_pools = retrieval.evaluate_judged_pools
score_ranking = retrieval.score_ranking


class RetrievalEvaluationTests(unittest.TestCase):
    def test_metrics_match_hand_calculated_ranking(self):
        ranking = list("abcdefghijkl")
        scores = score_ranking(ranking, {"b", "h", "l"})
        self.assertAlmostEqual(scores.recall_at_5, 1 / 3)
        self.assertAlmostEqual(scores.recall_at_10, 2 / 3)
        self.assertAlmostEqual(scores.mrr, 1 / 2)
        self.assertAlmostEqual(scores.ndcg_at_10, (1 / math.log2(3) + 1 / math.log2(9)) /
                               (1 + 1 / math.log2(3) + 1 / math.log2(4)))
        self.assertEqual(score_ranking([], {"b"}).mrr, 0)
        with self.assertRaisesRegex(ValueError, "without a judged positive"):
            score_ranking(ranking, set())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score_ranking(["b", "b"], {"b"})

    def test_only_judged_relevance_is_used_and_conflicts_are_reported(self):
        positive = document("topic discussion", "discuss")
        negative = document("unrelated article", "unrelated")
        conflict = document("topic conflict", "agree-copy")
        conflict = Document(conflict.text, conflict.sources + document(conflict.text, "unrelated-copy").sources)
        unjudged = document("topic topic topic", "unjudged")
        corpus = EvidenceCorpus(TRAIN, (positive, negative, conflict, unjudged), normalize)

        def row(identifier, label, query="topic"):
            return {"record_id": identifier, "claim": query, "label": label, "split": "train",
                    "label_quality": "INHERITED_DOCUMENT_RELATIONSHIP"}

        rows = [row("discuss", "RELEVANT"), row("unrelated", "UNRELATED"), row("agree-copy", "RELEVANT"),
                row("unrelated-copy", "UNRELATED"), row("unrelated", "UNRELATED", "another")]
        pools, conflicts = build_judged_pools(corpus, rows)
        result = evaluate_judged_pools(corpus, pools, conflicts, full_corpus_diagnostics=True)
        self.assertEqual(result["conflicting_query_document_pairs_excluded"], 1)
        self.assertEqual(result["evaluated"]["queries"], 1)
        self.assertEqual(result["evaluated"]["metrics"]["mrr"], 1)
        self.assertEqual(result["excluded_queries"][0]["reason"], "NO_JUDGED_POSITIVE")
        self.assertIsNone(result["candidate_count_at_least_5"]["metrics"])
        diag = result["per_query"][0]["full_corpus_diagnostics"]
        self.assertGreater(diag["ranked_count"], diag["judged_ranked_count"])
        with self.assertRaisesRegex(ValueError, "document relevance"):
            build_judged_pools(corpus, [row("discuss", "SUPPORTED")])
        with self.assertRaisesRegex(ValueError, "another partition"):
            build_judged_pools(corpus, [row("discuss", "RELEVANT") | {"split": "test"}])
