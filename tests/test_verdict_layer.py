"""Unit tests for verdict_layer.py - no GPU, no data, no network.

Run:  python -m unittest test_verdict_layer -v
"""

import copy
import unittest

from verdict_layer import DEFAULT_CONFIG, attach_verdict, decide_verdict


def internal_item(agree, disagree, discuss=0.0, unrelated=0.0, entailment=None,
                  contradiction=None, neutral=None, status="ASSESSED_TEXT_RELATION",
                  passed=True, passage_id="p1", document_id="d1"):
    item = {
        "origin": "INTERNAL_CORPUS",
        "document_id": document_id,
        "passage_id": passage_id,
        "rank": 1,
        "lexical_score": 0.42,
        "score_kind": "INTERNAL_TFIDF_MAX_PASSAGE_COSINE",
        "met_operational_criterion": True,
        "passed_to_haneen": passed,
        "excerpt": "نص المقطع " * 60,
        "provenance": [{"project_record_id": "R1"}],
        "source_url": None,
        "source_url_status": "NOT_PRESENT_IN_ARASTANCE_SOURCE_RECORDS",
        "existing_relevance": {"status": "NO_DATASET_LABEL_FOR_THIS_CLAIM_DOCUMENT_PAIR"},
        "stance_prediction": {
            "label": max(
                [("Agree", agree), ("Disagree", disagree), ("Discuss", discuss), ("Unrelated", unrelated)],
                key=lambda pair: pair[1],
            )[0],
            "scores": {"Agree": agree, "Disagree": disagree, "Discuss": discuss, "Unrelated": unrelated},
            "checkpoint": "results/.../best_checkpoint",
        },
        "nli_output": None,
    }
    if entailment is not None:
        item["nli_output"] = {
            "status": status,
            "relation": "entailment" if entailment > (contradiction or 0) else "contradiction",
            "scores": {"entailment": entailment, "contradiction": contradiction, "neutral": neutral},
            "checkpoint": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
            "revision": "8adb042d",
            "hypothesis": "claim",
            "premise": "article",
            "limitations": "Uncalibrated text relation, not ground truth.",
        }
    return item


def online_item(agree, disagree, entailment, contradiction, neutral=0.1,
                evidence_id="W1", url="https://example.org/a", span=(10, 210)):
    item = {
        "origin": "ONLINE_WEB",
        "evidence_id": evidence_id,
        "url": url,
        "final_url": url,
        "title": "t",
        "site_name": "example.org",
        "published_date": None,
        "retrieved_at": "2026-12-19T00:00:00+00:00",
        "search_provider": "ddgs:text",
        "search_query": "q",
        "provider_rank": 1,
        "provider_snippet": "s",
        "passage_text": "مقطع من الصفحة " * 20,
        "passage_span": list(span),
        "page_text_sha256": "0" * 64,
        "extraction_method": "trafilatura",
        "lexical_score": 0.31,
        "claim_term_coverage": 0.62,
        "score_kind": "ONLINE_SESSION_TFIDF_COSINE_NOT_COMPARABLE_TO_INTERNAL_SCORES",
        "content_type": "VERBATIM_EXTRACTED_PAGE_TEXT",
        "met_operational_criterion": True,
        "passed_to_haneen": True,
        "credibility_assessment": "NOT_ASSESSED (search rank and site name are not credibility signals)",
        "existing_relevance": {"status": "NO_DATASET_LABEL_FOR_WEB_SOURCES"},
        "stance_prediction": {"Agree": agree, "Disagree": disagree, "Discuss": 0.05, "Unrelated": 0.05},
        "nli_output": {
            "status": "ASSESSED_TEXT_RELATION",
            "relation": "entailment",
            "scores": {"entailment": entailment, "contradiction": contradiction, "neutral": neutral},
        },
    }
    return item


def report(internal=(), online=(), outcome="EVIDENCE_ANALYZED", abstained=False):
    return {
        "run_id": "run-test",
        "1_original_input": "claim",
        "5_retrieved_evidence": {"internal_corpus": list(internal), "online_web": list(online)},
        "10_supervisor_summary": {"outcome": outcome, "route": "INTERNAL_ONLY"},
        "11_limitations_and_abstention": {
            "factual_verdict": "NOT_ISSUED",
            "abstained": abstained,
            "abstention_reasons": [],
            "limitations": ["Stance and NLI outputs are model predictions..."],
        },
    }


class TestVerdictLayer(unittest.TestCase):
    def test_two_strong_support_items_are_supported_with_expected_confidence(self):
        # A: stance 0.8/0.1 -> 0.70 ; nli 0.9/0.05 -> 0.85 ; direction 0.775
        # B: stance 0.6/0.2 -> 0.40 ; nli 0.7/0.1  -> 0.60 ; direction 0.500
        # net 0.6375, margin (0.6375-0.25)/0.75 = 0.5167, agreement 1.0
        decision = decide_verdict(
            report(
                internal=[
                    internal_item(0.8, 0.1, 0.05, 0.05, entailment=0.9, contradiction=0.05, neutral=0.05),
                    internal_item(0.6, 0.2, 0.1, 0.1, entailment=0.7, contradiction=0.1, neutral=0.2,
                                  passage_id="p2", document_id="d2"),
                ]
            )
        )
        self.assertEqual(decision["factual_verdict"], "SUPPORTED")
        self.assertFalse(decision["abstained"])
        self.assertAlmostEqual(decision["rule"]["net_direction"], 0.6375, places=4)
        self.assertEqual(decision["rule"]["votes"], {"support": 2, "refute": 0, "neutral": 0})
        self.assertAlmostEqual(decision["confidence"], 0.758, places=3)
        self.assertEqual(decision["confidence_kind"], "UNCALIBRATED_MARGIN_0.5_TO_1.0")

    def test_symmetric_case_is_refuted(self):
        decision = decide_verdict(
            report(
                online=[
                    online_item(0.05, 0.9, 0.02, 0.9),
                    online_item(0.1, 0.8, 0.05, 0.85, evidence_id="W2", url="https://example.net/b"),
                ]
            )
        )
        self.assertEqual(decision["factual_verdict"], "REFUTED")
        self.assertGreaterEqual(decision["confidence"], 0.5)
        self.assertEqual(len(decision["source_urls"]), 2)

    def test_one_supporting_and_one_refuting_item_abstains_as_conflict(self):
        decision = decide_verdict(
            report(
                internal=[
                    internal_item(0.9, 0.02, 0.04, 0.04, entailment=0.95, contradiction=0.02, neutral=0.03),
                    internal_item(0.02, 0.9, 0.04, 0.04, entailment=0.02, contradiction=0.95, neutral=0.03,
                                  passage_id="p2", document_id="d2"),
                ]
            )
        )
        self.assertEqual(decision["factual_verdict"], "INSUFFICIENT")
        self.assertTrue(decision["abstained"])
        self.assertEqual(decision["abstention_reason"]["code"], "CONFLICTING_EVIDENCE")
        self.assertIsNone(decision["confidence"])

    def test_single_item_is_too_thin(self):
        decision = decide_verdict(
            report(internal=[internal_item(0.95, 0.01, 0.02, 0.02, entailment=0.97,
                                           contradiction=0.01, neutral=0.02)])
        )
        self.assertEqual(decision["abstention_reason"]["code"], "EVIDENCE_TOO_THIN")
        self.assertEqual(decision["considered_items"], 1)

    def test_neutral_stance_and_neutral_nli_give_weak_direction(self):
        decision = decide_verdict(
            report(
                internal=[
                    internal_item(0.05, 0.05, 0.85, 0.05, entailment=0.2, contradiction=0.2, neutral=0.6),
                    internal_item(0.1, 0.1, 0.75, 0.05, entailment=0.25, contradiction=0.25, neutral=0.5,
                                  passage_id="p2", document_id="d2"),
                ]
            )
        )
        self.assertEqual(decision["factual_verdict"], "INSUFFICIENT")
        self.assertEqual(decision["abstention_reason"]["code"], "WEAK_DIRECTION")
        self.assertEqual(decision["rule"]["votes"]["neutral"], 2)

    def test_unassessed_nli_falls_back_to_stance_only(self):
        item = internal_item(0.85, 0.05, 0.05, 0.05, entailment=0.0, contradiction=0.0, neutral=0.0,
                             status="NOT_ASSESSED_INPUT_TOO_LONG")
        item["nli_output"]["scores"] = None
        second = internal_item(0.8, 0.1, 0.05, 0.05, passage_id="p2", document_id="d2")
        decision = decide_verdict(report(internal=[item, second]))
        self.assertEqual(decision["factual_verdict"], "SUPPORTED")
        self.assertEqual(decision["evidence"][0]["sources"], ["STANCE"])
        self.assertIsNone(decision["evidence"][0]["nli_scores"])

    def test_logits_are_rejected_not_rescaled(self):
        bad = internal_item(0.5, 0.5, 0.0, 0.0)
        bad["stance_prediction"]["scores"] = {"Agree": 3.2, "Disagree": -1.1, "Discuss": 0.4, "Unrelated": 0.2}
        decision = decide_verdict(report(internal=[bad]))
        self.assertEqual(decision["considered_items"], 0)
        self.assertEqual(decision["inputs_missing"][0]["why"], "NO_USABLE_MODEL_SCORES")
        self.assertEqual(decision["factual_verdict"], "INSUFFICIENT")

    def test_items_not_passed_to_analysis_are_not_used(self):
        decision = decide_verdict(
            report(
                internal=[
                    internal_item(0.9, 0.02, 0.04, 0.04, entailment=0.9, contradiction=0.05,
                                  neutral=0.05, passed=False),
                    internal_item(0.9, 0.02, 0.04, 0.04, entailment=0.9, contradiction=0.05,
                                  neutral=0.05, passed=False, passage_id="p2"),
                ]
            )
        )
        self.assertEqual(decision["considered_items"], 0)
        self.assertEqual(len(decision["inputs_missing"]), 2)

    def test_citations_only_where_a_span_exists(self):
        decision = decide_verdict(
            report(
                internal=[internal_item(0.9, 0.02, 0.04, 0.04, entailment=0.9, contradiction=0.05,
                                        neutral=0.05)],
                online=[online_item(0.9, 0.02, 0.9, 0.05, evidence_id="W1")],
            )
        )
        self.assertEqual(len(decision["citations"]), 1)
        self.assertEqual(decision["citations"][0]["span"], [10, 210])
        self.assertTrue(decision["citations"][0]["quote"].startswith("مقطع"))
        self.assertEqual(decision["source_urls"], ["https://example.org/a"])

    def test_attach_verdict_preserves_supervisor_abstention_and_does_not_mutate(self):
        original = report(
            internal=[
                internal_item(0.9, 0.02, 0.04, 0.04, entailment=0.9, contradiction=0.05, neutral=0.05),
                internal_item(0.85, 0.05, 0.05, 0.05, entailment=0.8, contradiction=0.1, neutral=0.1,
                              passage_id="p2", document_id="d2"),
            ],
            outcome="ABSTAINED_NO_EVIDENCE",
            abstained=True,
        )
        snapshot = copy.deepcopy(original)
        out = attach_verdict(original)
        self.assertEqual(original, snapshot)  # pure
        section = out["11_limitations_and_abstention"]
        self.assertEqual(section["supervisor_abstained"], True)
        self.assertEqual(section["supervisor_factual_verdict"], "NOT_ISSUED")
        self.assertEqual(section["factual_verdict"], "SUPPORTED")
        self.assertFalse(section["abstained"])
        self.assertIn("verdict_layer", section)
        self.assertTrue(any("not ground truth" in line for line in section["limitations"]))

    def test_confidence_is_monotone_in_evidence_strength(self):
        weak = decide_verdict(
            report(
                internal=[
                    internal_item(0.65, 0.30, 0.03, 0.02, entailment=0.65, contradiction=0.30, neutral=0.05),
                    internal_item(0.65, 0.30, 0.03, 0.02, entailment=0.65, contradiction=0.30, neutral=0.05,
                                  passage_id="p2", document_id="d2"),
                ]
            )
        )
        strong = decide_verdict(
            report(
                internal=[
                    internal_item(0.95, 0.02, 0.02, 0.01, entailment=0.95, contradiction=0.02, neutral=0.03),
                    internal_item(0.95, 0.02, 0.02, 0.01, entailment=0.95, contradiction=0.02, neutral=0.03,
                                  passage_id="p2", document_id="d2"),
                ]
            )
        )
        self.assertEqual(weak["factual_verdict"], "SUPPORTED")
        self.assertEqual(strong["factual_verdict"], "SUPPORTED")
        self.assertLess(weak["confidence"], strong["confidence"])

    def test_deterministic_and_json_serialisable(self):
        import json

        sample = report(
            internal=[internal_item(0.9, 0.02, 0.04, 0.04, entailment=0.9, contradiction=0.05, neutral=0.05)],
            online=[online_item(0.85, 0.05, 0.9, 0.05)],
        )
        first = decide_verdict(sample)
        second = decide_verdict(sample)
        self.assertEqual(first, second)
        json.dumps(first, ensure_ascii=False)

    def test_unknown_config_key_is_refused(self):
        with self.assertRaises(KeyError):
            decide_verdict(report(), {"TAU_typo": 0.3})

    def test_config_override_moves_the_threshold(self):
        sample = report(
            internal=[
                internal_item(0.6, 0.2, 0.1, 0.1, entailment=0.6, contradiction=0.2, neutral=0.2),
                internal_item(0.6, 0.2, 0.1, 0.1, entailment=0.6, contradiction=0.2, neutral=0.2,
                              passage_id="p2", document_id="d2"),
            ]
        )
        strict = decide_verdict(sample, {"TAU": 0.9})
        self.assertEqual(strict["factual_verdict"], "INSUFFICIENT")
        self.assertEqual(strict["rule"]["thresholds"]["TAU"], 0.9)
        self.assertEqual(DEFAULT_CONFIG["TAU"], 0.25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
