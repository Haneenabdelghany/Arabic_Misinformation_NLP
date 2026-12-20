"""Read-only, partition-scoped lexical evidence retrieval."""

import json
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import asdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from haneen_phase1_extension import RELEVANCE, SOURCE_DIR, SOURCE_FILES, source_lookup
from haneen_phase1_validation import load_jsonl, read_preprocessor, sha256
from safety_policy import deny_test_access
from multi_agent_contracts import (
    NOTEBOOK, Document, EvidencePassage, Partition, RetrievalHit, RetrievalResult,
    SourceFamily, SourceReference, Span, text_hash,
)


Normalize = Callable[[str], str | None]
WORD_WEIGHT = 0.6
PASSAGE_SENTENCES = 3
PASSAGE_OVERLAP = 1
HIT_PASSAGES = 2
_BOUNDARY = re.compile(r"[!?؟؛]+|(?<!\d)[.]+|[.]+(?!\d)|\r?\n+")
_TERMINATOR_SUFFIX = re.compile(r"""[»”"')\]]*""")


def sentence_spans(text: str, span: Span | None = None) -> tuple[Span, ...]:
    """Keep punctuation and original offsets; decimal periods are not boundaries."""
    if not text and span is None:
        return ()
    span = span or Span(0, len(text))
    fragment = span.extract(text)
    starts = [0]
    for boundary in _BOUNDARY.finditer(fragment):
        if boundary.start() < starts[-1]:
            continue
        suffix = _TERMINATOR_SUFFIX.match(fragment, boundary.end())
        starts.append(suffix.end() if suffix else boundary.end())
    starts.append(len(fragment))
    result = []
    for left, right in zip(starts, starts[1:]):
        piece = fragment[left:right]
        if piece.strip():
            result.append(Span(span.start + left + len(piece) - len(piece.lstrip()),
                               span.start + left + len(piece.rstrip())))
    return tuple(result)


def _passages(document: Document) -> Iterable[EvidencePassage]:
    spans = sentence_spans(document.text)
    step = PASSAGE_SENTENCES - PASSAGE_OVERLAP
    for start in range(0, len(spans), step):
        end = min(start + PASSAGE_SENTENCES, len(spans))
        context = Span(spans[max(0, start - 1)].start, spans[min(end, len(spans) - 1)].end)
        yield EvidencePassage(document, Span(spans[start].start, spans[end - 1].end), context)
        if end == len(spans):
            break


def _fingerprint(value: object) -> str:
    return text_hash(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


class EvidenceCorpus:
    def __init__(
        self, partition: Partition, documents: Iterable[Document], normalize: Normalize,
        input_hashes: Mapping[str, str] | None = None,
        *, linked_claim_hashes: Mapping[str, str] | None = None,
    ):
        self.partition = Partition(partition)
        self.normalize = normalize
        self.documents = tuple(sorted(documents, key=lambda row: row.id))
        if not self.documents or len({doc.id for doc in self.documents}) != len(self.documents):
            raise ValueError("Corpus requires nonempty, deduplicated documents")
        for doc in self.documents:
            if not doc.text.strip() or not doc.sources:
                raise ValueError("Corpus document requires text and provenance")
            if any(ref.project_partition != self.partition for ref in doc.sources):
                raise ValueError("Document source does not belong to the selected partition")
        self.passages = tuple(p for doc in self.documents for p in _passages(doc))
        texts = [normalize(p.text) or "" for p in self.passages]
        self._indexes = []
        for vectorizer, weight in (
            (TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"), WORD_WEIGHT),
            (TfidfVectorizer(analyzer="char", ngram_range=(2, 5)), 1.0 - WORD_WEIGHT),
        ):
            if any(vectorizer.build_analyzer()(text) for text in texts):
                self._indexes.append((vectorizer, vectorizer.fit_transform(texts), weight))
        if not self._indexes:
            raise ValueError("Corpus produced no lexical features")
        self.input_hashes = tuple(sorted((input_hashes or {}).items()))
        self.linked_claim_hashes = tuple(sorted((linked_claim_hashes or {}).items()))
        self.fingerprint = _fingerprint(self.manifest())

    def manifest(self) -> dict:
        return {
            "partition": self.partition.value,
            "inputs": dict(self.input_hashes),
            "linked_claim_hashes": dict(self.linked_claim_hashes),
            "ranking": {"word_ngrams": [1, 2], "char_ngrams": [2, 5], "word_weight": WORD_WEIGHT,
                        "aggregation": "max_passage_cosine", "hit_passages": HIT_PASSAGES,
                        "passage_sentences": PASSAGE_SENTENCES, "overlap": PASSAGE_OVERLAP,
                        "required_neighbor_sentences": 1},
            "documents": [
                {"document_id": doc.id, "family_id": doc.family_id, "independence": doc.independence,
                 "family_provenance": asdict(doc.verified_source_family) if doc.verified_source_family else None,
                 "sources": [vars(ref) for ref in doc.sources]}
                for doc in self.documents
            ],
        }

    def rank(
        self, claim: str, top_k: int, candidates: Collection[str] | None = None,
    ) -> RetrievalResult:
        if not isinstance(claim, str) or type(top_k) is not int or top_k < 1:
            raise ValueError("Expected text and a positive integer top_k")
        normalized = self.normalize(claim)
        query_hash = text_hash(claim)
        base = (self.partition, self.fingerprint, query_hash)
        if not normalized:
            return RetrievalResult(*base, (), "EMPTY_QUERY")
        scores: dict[str, list[tuple[float, EvidencePassage]]] = defaultdict(list)
        available = {doc.id for doc in self.documents}
        allowed = available if candidates is None else set(candidates)
        if not allowed <= available:
            raise ValueError("Candidate pool contains a document outside the corpus")
        indices = [i for i, p in enumerate(self.passages) if p.document.id in allowed]
        if not indices:
            return RetrievalResult(*base, (), "NO_LEXICAL_MATCH")
        values = [0.0] * len(indices)
        for vectorizer, matrix, weight in self._indexes:
            query = vectorizer.transform([normalized])
            if query.nnz:
                partial = (matrix[indices] @ query.T).toarray().ravel()
                values = [value + weight * float(score) for value, score in zip(values, partial)]
        for index, value in zip(indices, values):
            if value > 0.0:
                passage = self.passages[index]
                scores[passage.document.id].append((value, passage))
        for items in scores.values():
            items.sort(key=lambda item: (-item[0], item[1].span.start, item[1].span.end))
        ranked = sorted(scores, key=lambda doc_id: (-scores[doc_id][0][0], doc_id))
        hits = tuple(
            RetrievalHit(rank, scores[doc_id][0][0], tuple(p for _, p in scores[doc_id][:HIT_PASSAGES]))
            for rank, doc_id in enumerate(ranked[:top_k], 1)
        )
        return RetrievalResult(*base, hits, "MATCHED" if hits else "NO_LEXICAL_MATCH")


def _unique_rows(path: Path, field: str) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required corpus input is missing: {path.name}")
    rows, errors = load_jsonl(path)
    if errors:
        raise ValueError(f"{path.name}: malformed records at lines {[e['line'] for e in errors[:5]]}")
    result = {}
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str) or not value or value in result:
            raise ValueError(f"{path.name}: invalid or duplicate {field}")
        result[value] = row
    return result


def build_evidence_corpus(
    project_root: Path, partition: Partition | str,
    *, verified_source_families: Mapping[str, SourceFamily] | None = None,
) -> EvidenceCorpus:
    root = Path(project_root).resolve()
    partition = Partition(partition)
    if partition.value == "test":
        deny_test_access("evidence corpus partition")
    name = f"document_relevance_{partition}.jsonl"
    original_path = root / "data" / "splits" / name
    enriched_path = root / "data" / "processed" / "splits" / name
    canonical_path = root / "data" / "processed" / "canonical_record_index.jsonl"
    manifest_path = root / "data" / "processed" / "metadata" / "modeling_handoff_manifest.json"
    notebook_path = root / NOTEBOOK
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    hashes = {}
    for path in (original_path, enriched_path, canonical_path, notebook_path, manifest_path):
        key = path.relative_to(root).as_posix()
        hashes[key] = sha256(path)
        if path in (original_path, enriched_path, canonical_path):
            expected = (manifest["source_split_files_sha256"][key] if path == original_path
                        else manifest["exports"][key]["sha256"])
            if hashes[key] != expected:
                raise ValueError(f"Corpus input does not match the recorded fingerprint: {key}")
    original_rows = _unique_rows(original_path, "record_id")
    enriched_rows = _unique_rows(enriched_path, "record_id")
    if original_rows.keys() != enriched_rows.keys():
        raise ValueError("Enriched corpus records do not match split membership")
    canonical = {}
    for cid, row in _unique_rows(canonical_path, "canonical_record_id").items():
        if row.get("dataset") == "AraStance" and row.get("project_record_id") in original_rows:
            record_id = row["project_record_id"]
            if record_id in canonical:
                raise ValueError("Duplicate project linkage in canonical index")
            canonical[record_id] = (cid, row)
    raw_rows = source_lookup(root)
    source_hashes = {
        (SOURCE_DIR / SOURCE_FILES[split][0]).as_posix(): SOURCE_FILES[split][2]
        for split in ("train", "validation")
    }
    hashes.update(source_hashes)
    normalize = read_preprocessor(notebook_path)
    expected_policy_split = (
        "train" if partition == Partition.TRAIN else "development"
    )
    expected_membership_decision = (
        "train_included" if partition == Partition.TRAIN
        else "development_evaluation_included"
    )
    references: dict[str, list[SourceReference]] = defaultdict(list)
    for record_id, base in sorted(original_rows.items()):
        row = enriched_rows[record_id]
        raw = raw_rows.get(record_id)
        linked = canonical.get(record_id)
        if raw is None or linked is None:
            raise ValueError(f"Missing original/canonical linkage: {record_id}")
        cid, canon = linked
        document = raw["article"]
        if (any(row.get(key) != value for key, value in base.items())
                or base["split"] != partition or row.get("project_split") != partition
                or row.get("dataset") != "AraStance" or canon.get("project_split") != partition
                or canon.get("group_id") != base["group_id"]
                or raw.get("policy_split") != expected_policy_split
                or raw.get("membership_decision") != expected_membership_decision
                or raw.get("group_id") != base["group_id"]
                or row.get("source_file") != raw["source_file"]
                or canon.get("source_file") != raw["source_file"]
                or canon.get("source_csv_row") != raw["source_csv_row"]
                or row.get("source_original_split") != raw["source_split"]
                or canon.get("source_split") != raw["source_split"]
                or row.get("source_record_id") != raw["id"] or canon.get("source_record_id") != raw["id"]
                or row.get("original_document") != document or canon.get("original_document") != document
                or normalize(document) != base["document"] or normalize(raw["claim"]) != base["claim"]
                or RELEVANCE.get(raw["stance"]) != base["label"]):
            raise ValueError(f"Mismatched evidence provenance or partition: {record_id}")
        references[document].append(SourceReference(
            cid, record_id, partition, raw["id"], raw["source_split"], raw["source_file"],
            source_hashes[raw["source_file"]], raw["source_csv_row"],
        ))
    families = verified_source_families or {}
    if not set(families) <= {text_hash(text) for text in references}:
        raise ValueError("Source family mapping references a document outside the corpus")
    return EvidenceCorpus(partition, (
        Document(text, tuple(refs), families.get(text_hash(text))) for text, refs in references.items()
    ), normalize, hashes, linked_claim_hashes={
        record_id: text_hash(row["claim"]) for record_id, row in original_rows.items()
    })


def retrieve_evidence(corpus: EvidenceCorpus, claim: str, top_k: int = 10) -> RetrievalResult:
    return corpus.rank(claim, top_k)
