import json
from pathlib import Path
import tempfile
import unittest

import haneen_phase1_validation as validation


class ValidationTests(unittest.TestCase):
    def test_preprocessor_reads_reorganized_notebook(self):
        root = Path(__file__).resolve().parents[1]
        result = validation.preprocessing_checks(root, {})
        self.assertTrue(all(probe["passed"] for probe in result["probes"]), result["probes"])

    def test_normalized_pair_leakage_with_different_ids_across_tasks(self):
        first = {"record_id": "a", "claim": "\u0646\u064e\u0635", "document": "document", "group_id": "g1"}
        second = {"record_id": "b", "claim": "\u0646\u0635", "document": "document", "group_id": "g2"}
        result = validation.leakage_checks({
            ("document_verification", "train"): [first],
            ("document_relevance", "test"): [second],
        })["all_tasks_combined"][1]
        self.assertEqual(result["claim_exact"], 0)
        self.assertEqual(result["pair_normalized"], 1)
        self.assertEqual(result["shared_normalized_pairs_with_different_ids"], 1)

    def test_malformed_fields_are_reported(self):
        metadata = {"label_mappings": validation.EXPECTED_MAPPINGS, "split_summary": []}
        row = {"record_id": [], "claim": 42, "document": {}, "label": [],
               "label_id": "2", "global_label_id": None, "group_id": [],
               "split": "train", "label_quality": "wrong", "evidence_scope": "wrong"}
        result = validation.dataset_info("document_verification", "train", [row], [], metadata)
        self.assertEqual(result["non_string_text"]["claim"], 1)
        self.assertEqual(result["non_string_text"]["document"], 1)
        self.assertEqual(result["label_id_mismatches"], 1)
        self.assertEqual(result["global_label_id_mismatches"], 1)
        links = validation.relationship_checks({("document_verification", "train"): [row]})
        self.assertEqual(links["train"]["verification_without_relevance_id"], 1)

    def test_local_and_global_ids_are_checked_separately(self):
        metadata = {"label_mappings": validation.EXPECTED_MAPPINGS, "split_summary": []}
        row = {"record_id": "a", "claim": "claim", "document": "document",
               "label": "INSUFFICIENT_EVIDENCE", "label_id": 2, "global_label_id": 2,
               "group_id": "g", "split": "test", "label_quality": "WEAK_DOCUMENT_SUPERVISION",
               "evidence_scope": "SINGLE_SUPPLIED_DOCUMENT"}
        result = validation.dataset_info("document_verification", "test", [row], [], metadata)
        self.assertEqual(result["label_id_mismatches"], 0)
        self.assertEqual(result["global_label_id_mismatches"], 1)

    def test_malformed_json_is_not_silently_discarded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_bytes((json.dumps({"record_id": "a"}) + "\nnot-json\n[]\n").encode("utf-8") + b"\xff\n")
            rows, errors = validation.load_jsonl(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual([error["line"] for error in errors], [2, 3, 4])


if __name__ == "__main__":
    unittest.main()
