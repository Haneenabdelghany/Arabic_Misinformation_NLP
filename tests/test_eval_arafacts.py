"""Unit tests for eval_arafacts.py - no GPU, no data files needed.

Run:  python -m unittest test_eval_arafacts -v
"""

import unittest

import eval_arafacts as E


class TestLabels(unittest.TestCase):
    def test_repo_vocabulary_and_ids(self):
        self.assertEqual(E.normalise_label("SUPPORTED"), "SUPPORTED")
        self.assertEqual(E.normalise_label("refuted"), "REFUTED")
        self.assertEqual(E.normalise_label(0), "SUPPORTED")
        self.assertEqual(E.normalise_label(1), "REFUTED")
        self.assertIsNone(E.normalise_label("MAYBE"))


class TestMetrics(unittest.TestCase):
    def test_known_confusion(self):
        pairs = [
            ("SUPPORTED", "SUPPORTED", 0.8),
            ("SUPPORTED", "ABSTAIN", None),
            ("REFUTED", "REFUTED", 0.7),
            ("REFUTED", "SUPPORTED", 0.55),
            ("REFUTED", "ABSTAIN", None),
        ]
        m = E.metrics(pairs)
        self.assertEqual((m["records"], m["answered"], m["abstained"]), (5, 3, 2))
        self.assertEqual(m["coverage"], 0.6)
        self.assertEqual(m["accuracy_among_answered"], 0.6667)
        # SUPPORTED: tp=1, fp=1 -> precision .5 ; answered gold=1 -> recall 1.0
        self.assertEqual(m["per_class"]["SUPPORTED"]["precision_answered"], 0.5)
        self.assertEqual(m["per_class"]["SUPPORTED"]["recall_answered"], 1.0)
        # REFUTED: tp=1, fp=0 -> precision 1.0 ; answered gold=2 -> recall .5
        self.assertEqual(m["per_class"]["REFUTED"]["precision_answered"], 1.0)
        self.assertEqual(m["per_class"]["REFUTED"]["recall_answered"], 0.5)
        # abstentions count as misses only in the overall recall
        self.assertEqual(m["per_class"]["REFUTED"]["recall_overall_abstain_counts_as_miss"], 0.3333)

    def test_constant_refuted_shows_why_accuracy_is_not_a_result(self):
        pairs = [("REFUTED", "REFUTED", None)] * 95 + [("SUPPORTED", "REFUTED", None)] * 5
        m = E.metrics(pairs)
        self.assertEqual(m["accuracy_among_answered"], 0.95)
        # REFUTED F1 = 2*0.95*1/(0.95+1) = 0.9744 ; SUPPORTED F1 = 0 -> macro ~0.487
        self.assertAlmostEqual(m["macro_f1_answered"], 0.4872, places=3)
        self.assertEqual(m["constant_predictor_baseline"]["always_REFUTED"]["accuracy_full_set"], 0.95)

    def test_three_way_macro_f1_punishes_abstention(self):
        all_abstain = [("REFUTED", "ABSTAIN", None)] * 9 + [("SUPPORTED", "ABSTAIN", None)]
        m = E.metrics(all_abstain)
        self.assertEqual(m["coverage"], 0.0)
        self.assertIsNone(m["accuracy_among_answered"])
        self.assertEqual(m["macro_f1_three_way"], 0.0)

    def test_unexpected_values_are_refused(self):
        with self.assertRaises(ValueError):
            E.metrics([("MAYBE", "REFUTED", None)])
        with self.assertRaises(ValueError):
            E.metrics([("REFUTED", "MAYBE", None)])
        with self.assertRaises(ValueError):
            E.metrics([])


class TestSeededSplit(unittest.TestCase):
    def records(self):
        return [{"record_id": "R%03d" % i, "group_id": "G%03d" % (i // 2)} for i in range(200)]

    def test_deterministic_and_disjoint(self):
        first, info = E.seeded_group_split(self.records())
        second, _ = E.seeded_group_split(self.records())
        self.assertEqual(first, second)
        self.assertEqual(info["groups"], 100)
        self.assertFalse(info["groups_equal_records"])
        self.assertEqual(len(first), 200)
        self.assertEqual(set(first.values()), {"train", "validation", "test"})

    def test_ratios_are_respected(self):
        assignment, _ = E.seeded_group_split(self.records())
        counts = {name: sum(1 for value in assignment.values() if value == name)
                  for name in ("train", "validation", "test")}
        self.assertEqual(counts["train"], 140)
        self.assertEqual(counts["validation"], 30)
        self.assertEqual(counts["test"], 30)

    def test_a_group_never_spans_two_splits(self):
        assignment, _ = E.seeded_group_split(self.records())
        by_group = {}
        for row in self.records():
            by_group.setdefault(row["group_id"], set()).add(assignment[row["record_id"]])
        self.assertTrue(all(len(splits) == 1 for splits in by_group.values()))

    def test_bad_ratios_are_refused(self):
        with self.assertRaises(ValueError):
            E.seeded_group_split(self.records(), ratios=(0.5, 0.5, 0.5))


class TestCalibration(unittest.TestCase):
    def test_bins_and_counts(self):
        pairs = [("REFUTED", "REFUTED", 0.55), ("REFUTED", "SUPPORTED", 0.55),
                 ("SUPPORTED", "SUPPORTED", 0.95), ("REFUTED", "ABSTAIN", None)]
        table = E.calibration_table(pairs)["bins"]
        by_bin = {row["confidence_bin"]: row for row in table}
        self.assertEqual(by_bin["0.50-0.60"]["n"], 2)
        self.assertEqual(by_bin["0.50-0.60"]["accuracy"], 0.5)
        self.assertEqual(by_bin["0.90-1.00"]["n"], 1)
        self.assertEqual(by_bin["0.90-1.00"]["accuracy"], 1.0)
        self.assertEqual(by_bin["0.70-0.80"]["n"], 0)


class TestOutcomeOf(unittest.TestCase):
    def test_decision_dict(self):
        self.assertEqual(E.outcome_of({"factual_verdict": "REFUTED", "abstained": False})[0], "REFUTED")
        self.assertEqual(E.outcome_of({"factual_verdict": "INSUFFICIENT", "abstained": True})[0], "ABSTAIN")
        self.assertEqual(E.outcome_of({"factual_verdict": "INSUFFICIENT_EVIDENCE"})[0], "ABSTAIN")

    def test_full_report_runs_the_verdict_layer(self):
        report = {
            "5_retrieved_evidence": {
                "internal_corpus": [
                    {"origin": "INTERNAL_CORPUS", "passage_id": "p%d" % i, "document_id": "d%d" % i,
                     "passed_to_haneen": True,
                     "stance_prediction": {"label": "Agree",
                                           "scores": {"Agree": 0.9, "Disagree": 0.02,
                                                      "Discuss": 0.04, "Unrelated": 0.04}},
                     "nli_output": {"status": "ASSESSED_TEXT_RELATION", "relation": "entailment",
                                    "scores": {"entailment": 0.9, "contradiction": 0.05, "neutral": 0.05}}}
                    for i in range(2)
                ],
                "online_web": [],
            },
            "11_limitations_and_abstention": {"factual_verdict": "NOT_ISSUED", "abstained": False,
                                              "limitations": []},
        }
        outcome, confidence = E.outcome_of(report)
        self.assertEqual(outcome, "SUPPORTED")
        self.assertGreaterEqual(confidence, 0.5)

    def test_unusable_verdict_is_refused(self):
        with self.assertRaises(ValueError):
            E.outcome_of({"factual_verdict": "MAYBE"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
