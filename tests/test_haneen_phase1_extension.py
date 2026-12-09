import ast
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import haneen_phase1_extension as extension


def sample_row(identifier, label):
    return {
        "record_id": identifier, "split": "train", "group_id": "group-" + identifier,
        "dataset": "AraStance", "source": {"stance": "Discuss"},
        "weak_verification_label": label, "relevance_label": "RELEVANT",
        "label_provenance": "WEAK_STANCE_MAPPING" if label else "INHERITED_STANCE_RELEVANCE_ONLY",
        "evidence_availability": "SUPPLIED_DOCUMENT", "context_category": "UNAVAILABLE",
    }


class ExtensionTests(unittest.TestCase):
    def test_balanced_sample_is_reproducible_and_records_probabilities(self):
        pool = [sample_row(f"{label}-{i}", label) for label in ("SUPPORTED", "REFUTED", None) for i in range(8)]
        pool.append({**sample_row("test-record", "SUPPORTED"), "split": "test"})
        first = extension.make_manifest(pool, {"source": "hash"}, target=9, seed=42)
        self.assertEqual(first, extension.make_manifest(pool, {"source": "hash"}, target=9, seed=42))
        self.assertEqual(first["version"], 4)
        self.assertFalse(first["representative"])
        self.assertEqual(first["selected_count"], 9)
        self.assertTrue(all(v["selected"] == 3 and v["inclusion_probability"] == 3 / 8
                            for v in first["strata"].values()))
        self.assertNotIn("test-record", [r["record_id"] for r in first["selected_records"]])

    def test_unknown_split_arafacts_are_included_without_assignment(self):
        stance = sample_row("stance-record", "SUPPORTED")
        facts = sample_row("facts-record", None)
        facts.update({
            "dataset": "AraFacts", "split": "UNKNOWN", "document": None,
            "source": {"id": "FACT_1", "original_label": "زائف", "normalized_label": "False"},
            "evidence_availability": "NO_EVIDENCE_URLS",
            "context_category": "NO_CONTEXT_CATEGORY",
        })
        manifest = extension.make_manifest([stance, facts], {}, target=2, seed=7)
        self.assertEqual({row["dataset"] for row in manifest["selected_records"]}, {"AraFacts", "AraStance"})
        facts_record = next(row for row in manifest["selected_records"] if row["dataset"] == "AraFacts")
        self.assertEqual(facts_record["split"], "UNKNOWN")
        self.assertIsNone(facts_record["existing_label"])
        self.assertEqual(facts_record["source"]["normalized_label"], "False")

    def test_arafacts_review_displays_raw_and_repaired_source_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = sample_row("facts-record", None)
            row.update({
                "dataset": "AraFacts", "split": "UNKNOWN", "document": None,
                "claim": "repaired claim", "presentation_context": "repaired description",
                "source": {
                    "id": "FACT_1", "source_file": "source.csv", "source_csv_row": 2,
                    "original_label": "زائف", "raw_original_label": "raw label",
                    "original_claim": "raw claim", "original_description": "raw description",
                    "normalized_label": "False", "fact_checker": "Outlet", "date": "2021-01-01",
                    "source_url": "https://example.invalid", "claim_urls": "[]", "evidence_urls": "[]",
                },
                "evidence_availability": "NO_EVIDENCE_URLS",
            })
            manifest = extension.make_manifest([row], {}, target=1)
            manifest_path = root / extension.MANIFEST_PATH
            manifest_path.parent.mkdir(parents=True)
            manifest_path.write_bytes(extension.json_bytes(manifest))
            (root / extension.REVIEW_PATH).parent.mkdir(parents=True, exist_ok=True)
            (root / extension.REVIEW_PATH).write_bytes(b"")
            (root / extension.PROGRESS_PATH).write_bytes(
                extension.json_bytes({"version": 1, "drafts": {}}))
            rendered = []
            with patch.object(extension, "verified_pool", return_value=([row], [], {}, {})), \
                 patch("IPython.display.display", side_effect=rendered.append), \
                 patch("builtins.input", return_value=":save"), \
                 contextlib.redirect_stdout(io.StringIO()):
                extension.review_next("reviewer-a", root)
            html = rendered[0].data
            self.assertIn("raw claim", html)
            self.assertIn("repaired claim", html)
            self.assertIn("raw description", html)
            self.assertIn("repaired description", html)
            self.assertEqual(extension.human_reviews(root, manifest), [])

    def test_existing_recovery_artifact_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact"
            extension.write_once(path, b"old")
            with self.assertRaises(ValueError):
                extension.write_once(path, b"new")
            self.assertEqual(path.read_bytes(), b"old")

    def test_review_draft_resume_duplicate_and_second_reviewer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = sample_row("record-1", "SUPPORTED")
            row.update({"claim": "claim", "document": "document",
                        "source": {"stance": "Agree", "source_split": "train",
                                   "source_file": "source.csv", "source_csv_row": 2}})
            manifest = extension.make_manifest([row], {}, target=1)
            (root / extension.MANIFEST_PATH).parent.mkdir(parents=True)
            (root / extension.MANIFEST_PATH).write_bytes(extension.json_bytes(manifest))
            (root / extension.REVIEW_PATH).write_bytes(b"")
            (root / extension.PROGRESS_PATH).write_bytes(extension.json_bytes({"version": 1, "drafts": {}}))
            original = {"claim": "claim", "article": "document"}
            inputs = ["SUPPORTED", ":save"]
            with patch.object(extension, "verified_pool", return_value=([row], [], {}, {})), \
                 patch.object(extension, "source_lookup", return_value={"record-1": original}), \
                 patch("IPython.display.display"), patch("builtins.input", side_effect=inputs), \
                 contextlib.redirect_stdout(io.StringIO()):
                extension.review_next("reviewer-a", root)
            self.assertEqual(extension.human_reviews(root, manifest), [])
            progress = json.loads((root / extension.PROGRESS_PATH).read_text(encoding="utf-8"))
            self.assertEqual(progress["drafts"]["reviewer-a"]["record-1"]["answers"]["factual_label"], "SUPPORTED")
            inputs = ["AGREE", "UNCLEAR", "PARTIAL", "MEDIUM", "-", "source passage", "-", "-"]
            with patch.object(extension, "verified_pool", return_value=([row], [], {}, {})), \
                 patch.object(extension, "source_lookup", return_value={"record-1": original}), \
                 patch.object(extension, "update_summary"), patch.object(extension, "notebook_proposals", return_value=[]), \
                 patch("IPython.display.display"), \
                 patch("builtins.input", side_effect=inputs), contextlib.redirect_stdout(io.StringIO()):
                extension.review_next("reviewer-a", root)
            reviews = extension.human_reviews(root, manifest)
            self.assertEqual(len(reviews), 1)
            self.assertEqual(reviews[0]["existing_weak_label"], "SUPPORTED")
            self.assertEqual(reviews[0]["evidence_support"], "source passage")
            answers = {key: reviews[0][key] for key in (*extension.LABELS, *extension.TEXT_FIELDS)}
            with self.assertRaises(ValueError):
                extension.save_review(root, manifest, "reviewer-a", "record-1", answers)
            with patch.object(extension, "update_summary"), patch.object(extension, "notebook_proposals", return_value=[]):
                extension.save_review(root, manifest, "reviewer-b", "record-1", answers)
            self.assertEqual(len(extension.human_reviews(root, manifest)), 2)
            corrected_answers = {**answers, "factual_label": "REFUTED"}
            with patch.object(extension, "update_summary"), patch.object(extension, "notebook_proposals", return_value=[]):
                extension.correct_review(root, manifest, "reviewer-a", "record-1", corrected_answers)
            corrected_reviews = extension.human_reviews(root, manifest)
            self.assertEqual(len(corrected_reviews), 2)
            self.assertEqual(next(r for r in corrected_reviews if r["reviewer_id"] == "reviewer-a")["factual_label"],
                             "REFUTED")
            audit = json.loads((root / extension.REVIEW_AUDIT_PATH).read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(audit["action"], "CORRECT")

    def test_quality_requires_actual_unique_reviews_and_computes_kappa(self):
        pool = [sample_row(f"r{i}", "SUPPORTED") for i in range(10)]
        manifest = extension.make_manifest(pool, {}, target=10)
        reviews = [{"record_id": row["record_id"], "reviewer_id": "a", "factual_label": "SUPPORTED",
                    "context_integrity": "UNCLEAR", "reviewer_confidence": "LOW", "error_category": ""}
                   for row in manifest["selected_records"]]
        self.assertEqual(extension.quality_analysis(reviews[:9], manifest)["status"], "INSUFFICIENT_REVIEWS")
        for row in reviews[:2]:
            reviews.append({**row, "reviewer_id": "b",
                            "factual_label": "REFUTED" if row["record_id"] == reviews[0]["record_id"] else "SUPPORTED"})
        report = extension.quality_analysis(reviews, manifest)
        self.assertEqual(report["reviewers"]["a"]["weak_label_agreement"], 1.0)
        self.assertEqual(report["reviewers"]["a"]["per_class"]["SUPPORTED"]["f1"], 1.0)
        self.assertEqual(report["inter_annotator_agreement"][0]["shared_records"], 2)
        self.assertEqual(report["inter_annotator_agreement"][0]["cohens_kappa"], 0.0)


def notebook_review_functions():
    notebook_path = Path(__file__).resolve().parents[1] / "Data_and_Speech_Pipeline_Reorganized.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = {cell.get("id"): cell for cell in notebook["cells"]}
    namespace = {"__name__": "__notebook_review_test__"}
    for cell_id in ("haneen-phase1-run", "haneen-extension-prepare"):
        source = "".join(cells[cell_id]["source"])
        tree = ast.parse(source, filename=str(notebook_path))
        first_function = min(node.lineno for node in tree.body if isinstance(node, ast.FunctionDef))
        nodes = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            or isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign)) and node.lineno < first_function
        ]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(notebook_path), "exec"), namespace)
    return namespace


def notebook_review_row(identifier, dataset):
    source = {"id": identifier, "source_file": "synthetic.csv", "source_csv_row": 2}
    row = {
        "record_id": identifier, "dataset": dataset, "group_id": None,
        "split": "train" if dataset == "AraStance" else "UNKNOWN",
        "claim": "REPAIRED_CLAIM", "document": "REPAIRED_DOCUMENT",
        "presentation_context": None, "source": source,
        "weak_verification_label": "SECRET_WEAK_LABEL",
        "relevance_label": "SECRET_RELEVANCE_LABEL", "label_provenance": "SECRET_PROVENANCE",
        "evidence_availability": "SUPPLIED_DOCUMENT", "context_category": "SECRET_CONTEXT_CATEGORY",
    }
    if dataset == "AraStance":
        source.update({"stance": "SECRET_STANCE_LABEL", "source_split": "train"})
    else:
        row.update({
            "document": None, "presentation_context": "REPAIRED_SOURCE_TEXT",
            "weak_verification_label": None, "relevance_label": None,
            "evidence_availability": "EVIDENCE_URLS_NOT_FETCHED",
        })
        source.update({
            "original_claim": "RAW_CLAIM", "original_description": "RAW_SOURCE_TEXT",
            "original_label": "SECRET_ORIGINAL_LABEL", "raw_original_label": "SECRET_RAW_LABEL",
            "normalized_label": "SECRET_NORMALIZED_LABEL", "source_category": "SECRET_SOURCE_CATEGORY",
            "normalized_category": "SECRET_NORMALIZED_CATEGORY", "fact_checker": "Synthetic outlet",
            "date": "2024-01-01", "source_url": "https://example.invalid/fact-check",
            "claim_urls": "['https://example.invalid/claim']",
            "evidence_urls": "['https://example.invalid/evidence']",
        })
    return row


class NotebookReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.namespace = notebook_review_functions()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.rows = [
            notebook_review_row("facts-1", "AraFacts"),
            notebook_review_row("stance-1", "AraStance"),
            notebook_review_row("stance-2", "AraStance"),
        ]
        self.originals = {
            row["record_id"]: {"claim": "ORIGINAL_CLAIM", "article": "ORIGINAL_DOCUMENT"}
            for row in self.rows if row["dataset"] == "AraStance"
        }
        self.manifest = self.namespace["make_manifest"](self.rows, {}, target=len(self.rows))
        (self.root / self.namespace["MANIFEST_PATH"]).parent.mkdir(parents=True)
        (self.root / self.namespace["MANIFEST_PATH"]).write_bytes(self.namespace["json_bytes"](self.manifest))
        (self.root / self.namespace["REVIEW_PATH"]).write_bytes(b"")
        (self.root / self.namespace["PROGRESS_PATH"]).write_bytes(
            self.namespace["json_bytes"]({"version": 1, "drafts": {}}))
        self.overrides = {
            "verified_pool": lambda root: (self.rows, [], Counter(), {}),
            "source_lookup": lambda root: self.originals,
            "notebook_proposals": lambda root: [],
            "update_summary": lambda *args: None,
        }

    def review(self, reviewer, inputs, record_id=None):
        rendered, output = [], io.StringIO()
        with patch.dict(self.namespace, self.overrides), \
             patch("IPython.display.display", side_effect=rendered.append), \
             patch("builtins.input", side_effect=inputs), contextlib.redirect_stdout(output):
            self.namespace["review_next"](reviewer, self.root, record_id=record_id)
        return [item.data for item in rendered], output.getvalue()

    def save_review(self, reviewer, record_id):
        answers = {
            "factual_label": "NOT_ASSESSABLE", "stance_label": "NOT_AVAILABLE",
            "context_integrity": "UNCLEAR", "evidence_quality": "NONE",
            "reviewer_confidence": "LOW", "review_notes": "notes",
            "evidence_support": "", "missing_information": "missing", "error_category": "",
        }
        with patch.dict(self.namespace, self.overrides):
            record = self.namespace["save_review"](self.root, self.manifest, reviewer, record_id, answers)
        return record, answers

    def test_blind_display_retains_original_text_and_distinguishes_unfetched_urls(self):
        stance_html, _ = self.review("reviewer-a", [":save"], "stance-1")
        facts_html, _ = self.review("reviewer-b", [":save"], "facts-1")
        stance, facts = stance_html[0], facts_html[0]
        for value in ("stance-1", "AraStance", "REPAIRED_CLAIM", "ORIGINAL_CLAIM",
                      "REPAIRED_DOCUMENT", "ORIGINAL_DOCUMENT", "SUPPLIED_DOCUMENT"):
            self.assertIn(value, stance)
        for value in ("facts-1", "AraFacts", "REPAIRED_CLAIM", "RAW_CLAIM",
                      "REPAIRED_SOURCE_TEXT", "RAW_SOURCE_TEXT", "EVIDENCE_URLS_NOT_FETCHED",
                      "https://example.invalid/fact-check", "https://example.invalid/claim",
                      "https://example.invalid/evidence"):
            self.assertIn(value, facts)
        self.assertIn("<b>Evidence document</b></p><pre style='white-space:pre-wrap'>Not retrieved", facts)
        for heading in ("Fact-check URL (not fetched)", "Claim URLs (not fetched)",
                        "Evidence URLs (not fetched)"):
            self.assertIn(f"<b>{heading}</b>", facts)
        for secret in ("SECRET_WEAK_LABEL", "SECRET_STANCE_LABEL", "SECRET_RELEVANCE_LABEL",
                       "SECRET_ORIGINAL_LABEL", "SECRET_RAW_LABEL", "SECRET_NORMALIZED_LABEL",
                       "SECRET_SOURCE_CATEGORY", "SECRET_NORMALIZED_CATEGORY",
                       "SECRET_PROVENANCE", "SECRET_CONTEXT_CATEGORY"):
            self.assertNotIn(secret, stance + facts)
        for heading in ("Existing weak pair-verification label", "Original outlet label",
                        "Dataset normalized label", "Raw source label", "Label provenance"):
            self.assertNotIn(heading, stance + facts)
        self.assertIn("synthetic.csv", stance)
        self.assertIn("Synthetic outlet", facts)
        self.assertEqual(self.namespace["human_reviews"](self.root, self.manifest), [])

    def test_available_arafacts_document_is_displayed_as_text(self):
        facts = self.rows[0]
        facts["document"] = "SUPPLIED_EVIDENCE_TEXT"
        facts["evidence_availability"] = "SUPPLIED_DOCUMENT"
        rendered, _ = self.review("reviewer", [":save"], "facts-1")
        self.assertIn("SUPPLIED_EVIDENCE_TEXT", rendered[0])
        self.assertIn("SUPPLIED_DOCUMENT", rendered[0])
        self.assertIn("Evidence URLs (not fetched)", rendered[0])

    def test_available_original_presentation_context_is_displayed(self):
        self.rows[1]["presentation_context"] = "ORIGINAL_PRESENTATION_CONTEXT"
        rendered, _ = self.review("reviewer", [":save"], "stance-1")
        self.assertIn("ORIGINAL_PRESENTATION_CONTEXT", rendered[0])

    def test_single_draft_resumes_before_any_new_record(self):
        answers = {"factual_label": "NOT_ASSESSABLE"}
        self.namespace["save_draft"](self.root, "reviewer", "stance-2", answers)
        rendered, _ = self.review("reviewer", [":save"])
        self.assertIn("stance-2", rendered[0])
        progress = json.loads((self.root / self.namespace["PROGRESS_PATH"]).read_text(encoding="utf-8"))
        self.assertEqual(progress["drafts"]["reviewer"]["stance-2"]["answers"], answers)
        self.assertEqual((self.root / self.namespace["REVIEW_PATH"]).read_bytes(), b"")

    def test_multiple_drafts_are_selectable_and_block_new_records(self):
        for identifier in ("facts-1", "stance-1"):
            self.namespace["save_draft"](self.root, "reviewer", identifier, {"review_notes": identifier})
        rendered, output = self.review("reviewer", ["stance-1", ":save"])
        self.assertIn("stance-1", rendered[0])
        self.assertIn("facts-1", output)
        rendered, _ = self.review("reviewer", [":save"], "facts-1")
        self.assertIn("facts-1", rendered[0])
        progress_path = self.root / self.namespace["PROGRESS_PATH"]
        before = progress_path.read_bytes()
        rendered, output = self.review("reviewer", [], "stance-2")
        self.assertEqual(rendered, [])
        self.assertIn("draft", output.lower())
        self.assertEqual(progress_path.read_bytes(), before)
        self.assertEqual((self.root / self.namespace["REVIEW_PATH"]).read_bytes(), b"")

    def test_resumed_draft_submission_preserves_other_drafts_and_metadata(self):
        self.namespace["save_draft"](
            self.root, "reviewer", "stance-2",
            {"factual_label": "NOT_ASSESSABLE", "stance_label": "NOT_AVAILABLE"})
        self.namespace["save_draft"](self.root, "reviewer", "facts-1", {"factual_label": "REFUTED"})
        rendered, _ = self.review(
            "reviewer", ["stance-2", "UNCLEAR", "NONE", "LOW", "notes", "-", "missing", "-", ":submit"])
        self.assertIn("stance-2", rendered[0])
        reviews = self.namespace["human_reviews"](self.root, self.manifest)
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0]["record_id"], "stance-2")
        self.assertEqual(reviews[0]["reviewer_id"], "reviewer")
        self.assertEqual(reviews[0]["factual_label"], "NOT_ASSESSABLE")
        self.assertEqual(reviews[0]["stance_label"], "NOT_AVAILABLE")
        self.assertEqual(reviews[0]["existing_relevance_label"], "SECRET_RELEVANCE_LABEL")
        self.assertTrue(reviews[0]["review_timestamp"].endswith("+00:00"))
        progress = json.loads((self.root / self.namespace["PROGRESS_PATH"]).read_text(encoding="utf-8"))
        self.assertNotIn("stance-2", progress["drafts"]["reviewer"])
        self.assertEqual(progress["drafts"]["reviewer"]["facts-1"]["answers"], {"factual_label": "REFUTED"})

    def test_completed_answers_remain_a_draft_until_explicit_submission(self):
        rendered, _ = self.review(
            "reviewer", ["NOT_ASSESSABLE", "NOT_AVAILABLE", "UNCLEAR", "NONE", "LOW",
                         "notes", "-", "missing", "-", ":save"], "stance-1")
        self.assertIn("stance-1", rendered[0])
        self.assertEqual(self.namespace["human_reviews"](self.root, self.manifest), [])
        progress = json.loads((self.root / self.namespace["PROGRESS_PATH"]).read_text(encoding="utf-8"))
        self.assertEqual(len(progress["drafts"]["reviewer"]["stance-1"]["answers"]), 9)
        self.review("reviewer", [":submit"])
        self.assertEqual(len(self.namespace["human_reviews"](self.root, self.manifest)), 1)

    def test_interruption_at_confirmation_keeps_complete_draft(self):
        for reviewer, interruption in (("keyboard", KeyboardInterrupt()), ("eof", EOFError())):
            self.review(
                reviewer, ["NOT_ASSESSABLE", "NOT_AVAILABLE", "UNCLEAR", "NONE", "LOW",
                           "notes", "-", "missing", "-", interruption], "stance-1")
        self.assertEqual(self.namespace["human_reviews"](self.root, self.manifest), [])
        progress = json.loads((self.root / self.namespace["PROGRESS_PATH"]).read_text(encoding="utf-8"))
        for reviewer in ("keyboard", "eof"):
            self.assertEqual(len(progress["drafts"][reviewer]["stance-1"]["answers"]), 9)

    def test_draft_menu_supports_numbers_and_cancel_without_changes(self):
        for identifier in ("facts-1", "stance-1"):
            self.namespace["save_draft"](self.root, "reviewer", identifier, {})
        progress_path = self.root / self.namespace["PROGRESS_PATH"]
        before = progress_path.read_bytes()
        rendered, output = self.review("reviewer", ["invalid", ":cancel"])
        self.assertEqual(rendered, [])
        self.assertIn("Choose one of the listed drafts", output)
        self.assertEqual(progress_path.read_bytes(), before)
        expected = next(row["record_id"] for row in self.namespace["interleaved_review_queue"](self.manifest)
                        if row["record_id"] in {"facts-1", "stance-1"})
        rendered, _ = self.review("reviewer", ["1", ":save"])
        self.assertIn(expected, rendered[0])

    def test_submitted_records_are_not_reopened_and_metadata_is_retained(self):
        saved, answers = self.save_review("reviewer", "stance-1")
        self.assertEqual(saved["record_id"], "stance-1")
        self.assertEqual(saved["existing_weak_label"], "SECRET_WEAK_LABEL")
        self.assertEqual(saved["existing_source_label"], "SECRET_STANCE_LABEL")
        self.assertEqual(saved["existing_relevance_label"], "SECRET_RELEVANCE_LABEL")
        self.assertEqual(saved["label_provenance"], "SECRET_PROVENANCE")
        with patch.dict(self.namespace, self.overrides), self.assertRaises(ValueError):
            self.namespace["save_review"](self.root, self.manifest, "reviewer", "stance-1", answers)
        rendered, output = self.review("reviewer", [], "stance-1")
        self.assertEqual(rendered, [])
        self.assertIn("unreviewed", output.lower())
        expected = next(row["record_id"] for row in self.namespace["interleaved_review_queue"](self.manifest)
                        if row["record_id"] != "stance-1")
        rendered, _ = self.review("reviewer", [":save"])
        self.assertIn(expected, rendered[0])
        rendered, _ = self.review("second-reviewer", [":save"], "stance-1")
        self.assertIn("stance-1", rendered[0])

    def test_submitted_record_with_stale_draft_is_not_reopened(self):
        self.save_review("reviewer", "stance-1")
        self.namespace["save_draft"](self.root, "reviewer", "stance-1", {"review_notes": "stale"})
        rendered, output = self.review("reviewer", [":save"])
        self.assertIn("already submitted", output)
        self.assertNotIn("stance-1", rendered[0])
        progress = json.loads((self.root / self.namespace["PROGRESS_PATH"]).read_text(encoding="utf-8"))
        self.assertEqual(progress["drafts"]["reviewer"]["stance-1"]["answers"], {"review_notes": "stale"})
        self.assertEqual(len(self.namespace["human_reviews"](self.root, self.manifest)), 1)

    def test_arafacts_hidden_source_metadata_remains_linked(self):
        saved, _ = self.save_review("reviewer", "facts-1")
        selected = next(row for row in self.manifest["selected_records"] if row["record_id"] == saved["record_id"])
        self.assertEqual(saved["existing_source_label"], "SECRET_ORIGINAL_LABEL")
        self.assertEqual(saved["normalized_source_label"], "SECRET_NORMALIZED_LABEL")
        self.assertEqual(selected["source"]["raw_original_label"], "SECRET_RAW_LABEL")
        self.assertEqual(selected["source"]["source_category"], "SECRET_SOURCE_CATEGORY")
        self.assertEqual(saved["label_provenance"], "SECRET_PROVENANCE")

    def test_correction_keeps_prior_annotation_in_audit(self):
        old, answers = self.save_review("reviewer", "stance-1")
        with patch.dict(self.namespace, self.overrides):
            corrected = self.namespace["correct_review"](
                self.root, self.manifest, "reviewer", "stance-1", {**answers, "factual_label": "REFUTED"})
        audit = json.loads((self.root / self.namespace["REVIEW_AUDIT_PATH"]).read_text(encoding="utf-8"))
        self.assertEqual(audit["prior"], old)
        self.assertEqual(audit["replacement"], corrected)
        self.assertEqual(corrected["existing_relevance_label"], "SECRET_RELEVANCE_LABEL")
        self.assertEqual(self.namespace["human_reviews"](self.root, self.manifest), [corrected])

    def test_legacy_reviews_without_relevance_field_are_preserved(self):
        old, _ = self.save_review("reviewer", "stance-1")
        old.pop("existing_relevance_label")
        (self.root / self.namespace["REVIEW_PATH"]).write_text(json.dumps(old) + "\n", encoding="utf-8")
        self.assertEqual(self.namespace["human_reviews"](self.root, self.manifest), [old])

    def test_interleaved_queue_preserves_every_synthetic_id(self):
        records = (
            [{"record_id": f"facts-{i:03}", "dataset": "AraFacts", "split": "UNKNOWN",
              "stratum": f"facts-stratum-{i % 3}"} for i in range(196)]
            + [{"record_id": f"stance-{i:03}", "dataset": "AraStance", "split": "train",
                "stratum": f"stance-stratum-{i % 3}"} for i in range(104)]
        )
        original_records = [row.copy() for row in records]
        manifest = {"selected_records": records}
        queue = self.namespace["interleaved_review_queue"](manifest)
        self.assertEqual(len(queue), 300)
        self.assertEqual({row["record_id"] for row in queue}, {row["record_id"] for row in records})
        self.assertEqual(Counter(row["dataset"] for row in queue[:30]), {"AraFacts": 20, "AraStance": 10})
        for dataset in ("AraFacts", "AraStance"):
            self.assertEqual([row["record_id"] for row in queue if row["dataset"] == dataset],
                             [row["record_id"] for row in records if row["dataset"] == dataset])
        self.assertEqual(manifest["selected_records"], original_records)
        with self.assertRaises(ValueError):
            self.namespace["interleaved_review_queue"]({"selected_records": records + [records[0]]})


if __name__ == "__main__":
    unittest.main()
