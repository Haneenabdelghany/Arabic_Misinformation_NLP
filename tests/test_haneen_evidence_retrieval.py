import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from notebook_test_support import CORE_CELLS, ROOT, load_notebook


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

    def test_corpus_builder_checks_fingerprints_and_deduplicates_linked_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(ROOT / NOTEBOOK, root / NOTEBOOK)
            source_dir = root / retrieval.SOURCE_DIR
            source_dir.mkdir(parents=True)
            claim = "ثلوج الجبال"
            article = "تساقطت الثلوج على الجبال."
            source_files = {}
            for split in ("train", "validation", "test"):
                name = f"synthetic_{split}.csv"
                raw = source_dir / name
                with raw.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["id", "claim", "article", "stance"])
                    if split == "train":
                        writer.writerows([(1, claim, article, "Discuss"), (2, claim, article, "Agree")])
                source_files[split] = name, 2 if split == "train" else 0, sha256(raw)
            source_file = (retrieval.SOURCE_DIR / source_files["train"][0]).as_posix()
            base, enriched, canonical = [], [], []
            for i, stance in enumerate(("Discuss", "Agree"), 1):
                record_id = f"ARASTANCE_train_{i}_{i - 1}"
                row = {"record_id": record_id, "claim": claim, "document": article, "label": "RELEVANT",
                       "group_id": "g1", "split": "train", "label_quality": "INHERITED_DOCUMENT_RELATIONSHIP"}
                base.append(row)
                enriched.append(row | {"dataset": "AraStance", "project_split": "train", "source_file": source_file,
                                       "source_original_split": "train", "original_document": article,
                                       "source_record_id": str(i), "source_stance": stance})
                canonical.append({"canonical_record_id": record_id, "project_record_id": record_id,
                                  "project_split": "train", "group_id": "g1", "source_file": source_file,
                                  "source_csv_row": i + 1, "source_split": "train", "source_record_id": str(i),
                                  "original_document": article, "dataset": "AraStance"})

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
            with patch.object(retrieval, "SOURCE_FILES", source_files):
                corpus = retrieval.build_evidence_corpus(root, TRAIN)
                self.assertEqual(len(corpus.documents), 1)
                self.assertEqual(len(corpus.documents[0].sources), 2)
                self.assertEqual(corpus.rank(claim, 2).hits[0].document.text, article)
                changed = dict(enriched[0], project_split="test")
                fingerprints[derived]["sha256"] = put(derived, [changed, enriched[1]])
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    retrieval.build_evidence_corpus(root, TRAIN)
                put("data/processed/metadata/modeling_handoff_manifest.json", [
                    {"source_split_files_sha256": {original: initial}, "exports": fingerprints}
                ])
                with self.assertRaisesRegex(ValueError, "provenance or partition"):
                    retrieval.build_evidence_corpus(root, TRAIN)
