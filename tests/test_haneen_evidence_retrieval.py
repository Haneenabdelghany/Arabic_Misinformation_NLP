import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import haneen_phase1_extension as extension
from notebook_test_support import CORE_CELLS, ROOT, load_notebook
from safety_policy import SafetyViolation


retrieval = load_notebook(*CORE_CELLS, "phase-a-evidence-api", "mig-retrieval-evaluation")
NOTEBOOK = retrieval.NOTEBOOK
Document, Partition = retrieval.Document, retrieval.Partition
SourceFamily, SourceReference = retrieval.SourceFamily, retrieval.SourceReference
sha256 = retrieval.sha256
TRAIN = Partition.TRAIN


def document(text, identifier, partition=TRAIN, *, family=None):
    return Document(text, (SourceReference(
        "canonical-" + identifier, identifier, partition, identifier, partition.value,
        "synthetic.csv", "0" * 64, 2,
    ),), SourceFamily(family, "synthetic://source-family") if family else None)


def normalize(text):
    return " ".join(text.split()) or None


class EvidenceRetrievalTests(unittest.TestCase):
    def test_arabic_ranking_oov_and_original_passage_provenance(self):
        preprocess = retrieval.preprocess_arabic_text
        first = document("العاصمة القديمة بعيدة. تغطي الثلوج قمم الجبال. وتسقط الثلوج شتاءً.", "a")
        second = document("أعلن المرصد عن زخات ثلجية خفيفة.", "b")
        distractor = document("اختبار القطار الكهربائي على مسار جديد.", "c")
        corpus = retrieval.EvidenceCorpus(TRAIN, (distractor, second, first), preprocess)
        result = retrieval.retrieve_evidence(corpus, "ثلــوج قمم الجبال", 2)
        self.assertEqual(result.status, "MATCHED")
        self.assertEqual(result.hits[0].document, first)
        self.assertEqual(result.hits[0].rank, 1)
        best = result.hits[0].passages[0]
        self.assertIn("تغطي الثلوج", best.text)
        self.assertEqual(best.span.extract(first.text), best.text)
        self.assertEqual(best.document.sources[0].project_record_id, "a")
        self.assertEqual(retrieval.retrieve_evidence(corpus, "🦊").status, "NO_LEXICAL_MATCH")
        self.assertEqual(retrieval.retrieve_evidence(corpus, "  ").status, "EMPTY_QUERY")
        self.assertEqual(result, retrieval.retrieve_evidence(
            retrieval.EvidenceCorpus(TRAIN, (second, first, distractor), preprocess), "ثلــوج قمم الجبال", 2))

    def test_tied_scores_are_stable_and_partition_mixing_is_rejected(self):
        docs = [document("topic X", "a"), document("topic Y", "b")]
        corpus = retrieval.EvidenceCorpus(TRAIN, docs, normalize)
        ranked = corpus.rank("topic", 2).hits
        self.assertEqual(ranked[0].lexical_score, ranked[1].lexical_score)
        self.assertEqual([hit.document.id for hit in ranked], sorted(doc.id for doc in docs))
        with self.assertRaisesRegex(ValueError, "partition"):
            retrieval.EvidenceCorpus(TRAIN, (*docs, document("test only", "t", Partition.TEST)), normalize)
        with self.assertRaisesRegex(ValueError, "outside the corpus"):
            corpus.rank("topic", 2, {"absent-id"})

    def test_windows_keep_sentence_neighbors_and_decimal_intact(self):
        text = "السياق الأول. الرقم 2.5 فقط. نتيجة التقرير؟ السياق الرابع. والخامس."
        spans = retrieval.sentence_spans(text)
        self.assertEqual(len(spans), 5)
        self.assertEqual(spans[1].extract(text), "الرقم 2.5 فقط.")
        corpus = retrieval.EvidenceCorpus(TRAIN, (document(text, "id"),), normalize)
        first, second = corpus.passages
        self.assertTrue(first.span.contains(spans[2]))
        self.assertTrue(second.span.contains(spans[2]))
        self.assertTrue(first.context_span.contains(spans[3]))
        self.assertTrue(second.context_span.contains(spans[1]))

    def test_source_lookup_uses_only_approved_rows_and_preserves_source_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_files = {
                "train": ("synthetic_train.csv", 10, "a" * 64),
                "validation": ("synthetic_validation.csv", 4, "b" * 64),
            }
            approved = {
                "train": [{
                    "id": "11", "claim": "approved train", "article": "article",
                    "stance": "Agree", "source_split": "train", "policy_split": "train",
                    "csv_row": "5", "source_row": "train:5", "group_id": "g-train",
                    "membership_decision": "train_included",
                }],
                "development": [{
                    "id": "22", "claim": "approved development", "article": "article",
                    "stance": "Disagree", "source_split": "validation",
                    "policy_split": "development", "csv_row": "3",
                    "source_row": "validation:3", "group_id": "g-development",
                    "membership_decision": "development_evaluation_included",
                }],
            }

            def load_rows(split):
                return [dict(row) for row in approved[split]]

            with (
                patch.object(extension, "ROOT", root),
                patch.object(extension, "SOURCE_FILES", source_files),
                patch.object(extension, "load_primary_rows", side_effect=load_rows),
            ):
                lookup = extension.source_lookup(root)
                self.assertEqual(
                    set(lookup),
                    {"ARASTANCE_train_11_3", "ARASTANCE_validation_22_11"},
                )
                self.assertEqual(lookup["ARASTANCE_train_11_3"]["group_id"], "g-train")
                self.assertEqual(
                    lookup["ARASTANCE_validation_22_11"]["membership_decision"],
                    "development_evaluation_included",
                )

                with patch.object(
                    extension, "load_primary_rows",
                    return_value=[*approved["train"], *approved["train"]],
                ):
                    with self.assertRaisesRegex(SafetyViolation, "Duplicate approved source"):
                        extension.source_lookup(root)

                malformed = dict(approved["train"][0], csv_row="not-a-row")
                with patch.object(
                    extension, "load_primary_rows",
                    side_effect=lambda split: [malformed] if split == "train" else [],
                ):
                    with self.assertRaisesRegex(SafetyViolation, "invalid source row"):
                        extension.source_lookup(root)

                with patch.object(
                    extension, "load_primary_rows",
                    side_effect=AssertionError("Test must be denied before loading"),
                ), self.assertRaisesRegex(SafetyViolation, "Test access is denied"):
                    extension.source_lookup(root, include_test=True)

    def test_corpus_builder_checks_fingerprints_and_deduplicates_linked_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(ROOT / NOTEBOOK, root / NOTEBOOK)
            source_dir = root / retrieval.SOURCE_DIR
            source_dir.mkdir(parents=True)
            claims = ("ثلوج الجبال", "قمم الجبال")
            article = "تساقطت الثلوج على الجبال."
            source_files = {}
            for split in ("train", "validation"):
                name = f"synthetic_{split}.csv"
                raw = source_dir / name
                with raw.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["id", "claim", "article", "stance"])
                    if split == "train":
                        writer.writerows([
                            (1, claims[0], article, "Agree"),
                            (2, claims[1], article, "Agree"),
                            (3, "unlisted conflict", article, "Agree"),
                            (4, "unlisted conflict", article, "Disagree"),
                        ])
                source_files[split] = name, 4 if split == "train" else 0, sha256(raw)
            source_file = (retrieval.SOURCE_DIR / source_files["train"][0]).as_posix()
            base, enriched, canonical = [], [], []
            approved_rows = []
            for i, claim in enumerate(claims, 1):
                group_id = f"g{i}"
                record_id = f"ARASTANCE_train_{i}_{i - 1}"
                row = {
                    "record_id": record_id, "claim": claim, "document": article,
                    "label": "RELEVANT", "group_id": group_id, "split": "train",
                    "label_quality": "INHERITED_DOCUMENT_RELATIONSHIP",
                }
                base.append(row)
                enriched.append(row | {
                    "dataset": "AraStance", "project_split": "train",
                    "source_file": source_file, "source_original_split": "train",
                    "original_document": article, "source_record_id": str(i),
                    "source_stance": "Agree",
                })
                canonical.append({
                    "canonical_record_id": record_id, "project_record_id": record_id,
                    "project_split": "train", "group_id": group_id,
                    "source_file": source_file, "source_csv_row": i + 1,
                    "source_split": "train", "source_record_id": str(i),
                    "original_document": article, "dataset": "AraStance",
                })
                approved_rows.append({
                    "id": str(i), "claim": claim, "article": article, "stance": "Agree",
                    "source_split": "train", "policy_split": "train",
                    "source_row": f"train:{i + 1}", "csv_row": str(i + 1),
                    "group_id": group_id, "membership_decision": "train_included",
                })

            def put(relative, records):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
                return sha256(path)

            original = "data/splits/document_relevance_train.jsonl"
            initial = put(original, base)
            derived = "data/processed/splits/document_relevance_train.jsonl"
            index = "data/processed/canonical_record_index.jsonl"
            fingerprints = {derived: {"sha256": put(derived, enriched)}, index: {"sha256": put(index, canonical)}}
            put("data/processed/metadata/modeling_handoff_manifest.json", [
                {"source_split_files_sha256": {original: initial}, "exports": fingerprints}
            ])
            with (
                patch.object(retrieval, "SOURCE_FILES", source_files),
                patch.object(extension, "ROOT", root),
                patch.object(extension, "SOURCE_FILES", source_files),
                patch.object(
                    extension, "load_primary_rows",
                    side_effect=lambda split: list(approved_rows) if split == "train" else [],
                ),
            ):
                corpus = retrieval.build_evidence_corpus(root, TRAIN)
                self.assertEqual(len(corpus.documents), 1)
                self.assertEqual(len(corpus.documents[0].sources), 2)
                self.assertEqual(corpus.rank(claims[0], 2).hits[0].document.text, article)
                conflict_base, conflict_enriched, conflict_canonical = [], [], []
                for i, stance in ((3, "Agree"), (4, "Disagree")):
                    record_id = f"ARASTANCE_train_{i}_{i - 1}"
                    row = {
                        "record_id": record_id, "claim": "unlisted conflict",
                        "document": article, "label": "RELEVANT",
                        "group_id": "excluded-conflict", "split": "train",
                        "label_quality": "INHERITED_DOCUMENT_RELATIONSHIP",
                    }
                    conflict_base.append(row)
                    conflict_enriched.append(row | {
                        "dataset": "AraStance", "project_split": "train",
                        "source_file": source_file, "source_original_split": "train",
                        "original_document": article, "source_record_id": str(i),
                        "source_stance": stance,
                    })
                    conflict_canonical.append({
                        "canonical_record_id": record_id, "project_record_id": record_id,
                        "project_split": "train", "group_id": "excluded-conflict",
                        "source_file": source_file, "source_csv_row": i + 1,
                        "source_split": "train", "source_record_id": str(i),
                        "original_document": article, "dataset": "AraStance",
                    })
                conflict_original_hash = put(original, [*base, *conflict_base])
                fingerprints[derived]["sha256"] = put(
                    derived, [*enriched, *conflict_enriched]
                )
                fingerprints[index]["sha256"] = put(
                    index, [*canonical, *conflict_canonical]
                )
                put("data/processed/metadata/modeling_handoff_manifest.json", [
                    {"source_split_files_sha256": {original: conflict_original_hash},
                     "exports": fingerprints}
                ])
                with self.assertRaisesRegex(ValueError, "Missing original/canonical linkage"):
                    retrieval.build_evidence_corpus(root, TRAIN)
                put(original, base)
                fingerprints[derived]["sha256"] = put(derived, enriched)
                fingerprints[index]["sha256"] = put(index, canonical)
                put("data/processed/metadata/modeling_handoff_manifest.json", [
                    {"source_split_files_sha256": {original: initial}, "exports": fingerprints}
                ])
                changed = dict(enriched[0], project_split="test")
                fingerprints[derived]["sha256"] = put(derived, [changed, enriched[1]])
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    retrieval.build_evidence_corpus(root, TRAIN)
                put("data/processed/metadata/modeling_handoff_manifest.json", [
                    {"source_split_files_sha256": {original: initial}, "exports": fingerprints}
                ])
                with self.assertRaisesRegex(ValueError, "provenance or partition"):
                    retrieval.build_evidence_corpus(root, TRAIN)
