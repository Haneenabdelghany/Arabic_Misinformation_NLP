"""Read-only evidence and provenance handoffs used by the notebook agents."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from hashlib import sha256


NOTEBOOK = "Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb"
CHECKPOINT_A = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"


def text_hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


class Partition(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True)
class Span:
    """Half-open Unicode character offsets into the original text."""

    start: int
    end: int

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not (0 <= self.start < self.end):
            raise ValueError(f"Invalid span: {self.start}:{self.end}")

    def contains(self, other: "Span") -> bool:
        return self.start <= other.start and other.end <= self.end

    def extract(self, text: str) -> str:
        if self.end > len(text):
            raise ValueError("Span exceeds the original text")
        return text[self.start:self.end]


@dataclass(frozen=True)
class SourceReference:
    canonical_record_id: str
    project_record_id: str
    project_partition: Partition
    source_record_id: str
    source_split: str
    source_path: str
    source_sha256: str
    source_csv_row: int


@dataclass(frozen=True)
class SourceFamily:
    identifier: str
    provenance_reference: str

    def __post_init__(self):
        if not self.identifier.strip() or not self.provenance_reference.strip():
            raise ValueError("A known source family requires an identifier and provenance reference")


@dataclass(frozen=True)
class Document:
    text: str
    sources: tuple[SourceReference, ...]
    verified_source_family: SourceFamily | None = None

    @property
    def id(self) -> str:
        return text_hash(self.text)

    @property
    def family_id(self) -> str:
        if self.verified_source_family is not None:
            return f"verified:{self.verified_source_family.identifier}"
        return f"unknown:{self.id}"

    @property
    def independence(self) -> str:
        return ("KNOWN_SOURCE_RELATIONSHIP" if self.verified_source_family is not None
                else "INDEPENDENCE_UNESTABLISHED")


@dataclass(frozen=True)
class EvidencePassage:
    document: Document
    span: Span
    required_context: Span | None = None

    @property
    def context_span(self) -> Span:
        return self.required_context or self.span

    @property
    def text(self) -> str:
        return self.span.extract(self.document.text)

    @property
    def id(self) -> str:
        return f"{self.document.id}:{self.span.start}:{self.span.end}"


@dataclass(frozen=True)
class RetrievalHit:
    rank: int
    lexical_score: float
    passages: tuple[EvidencePassage, ...]

    @property
    def document(self) -> Document:
        return self.passages[0].document


@dataclass(frozen=True)
class RetrievalResult:
    partition: Partition
    corpus_fingerprint: str
    query_sha256: str
    hits: tuple[RetrievalHit, ...]
    status: str


@dataclass(frozen=True)
class SourceAttribution:
    canonical_record_id: str
    project_record_id: str
    partition: str
    source_record_id: str
    source_path: str
    source_sha256: str
    source_csv_row: int


@dataclass(frozen=True)
class RetrievedEvidence:
    document_id: str
    passage_id: str
    rank: int
    score: float
    score_kind: str
    text: str
    sources: tuple[SourceAttribution, ...]


@dataclass(frozen=True)
class JanaOutput:
    status: str
    partition: str
    ranking_method: str
    dense_status: str
    corpus_fingerprint: str
    query_sha256: str
    evidence: tuple[RetrievedEvidence, ...]


class ContextRule(StrEnum):
    POPULATION = "POPULATION_SCOPE_BROADENING"
    TIME = "PAST_EVENT_PRESENTED_AS_CURRENT"
    DENOMINATOR = "DENOMINATOR_SUBSTITUTION"
    COMPARISON = "COMPARISON_SCOPE_BROADENING"


class ScopeRelation(StrEnum):
    VERIFIED_STRICT_SUPERSET = "VERIFIED_STRICT_SUPERSET"
    SAME_EVENT = "SAME_EVENT"
    SAME_METRIC_AND_UNITS = "SAME_METRIC_AND_UNITS"


@dataclass(frozen=True)
class Citation:
    document_id: str
    passage_id: str
    span: Span
    quote: str


@dataclass(frozen=True)
class Presentation:
    artifact_id: str
    text: str
    source_reference: str
    version: str
    content_sha256: str
    claim_sha256: str
    published_at: datetime | None = None


@dataclass(frozen=True)
class ScopeRelationEvidence:
    relation_id: str
    presentation_artifact_id: str
    presentation_version: str
    presentation_sha256: str
    rule: ContextRule
    evidence_document_id: str
    evidence_span: Span
    evidence_sha256: str
    presentation_span: Span
    entity: str
    metric: str
    observed_scope: str
    reference_scope: str
    scope_relation: ScopeRelation
    relation_reference: str
    relation_version: str
    relation_text: str
    relation_sha256: str
    relation_quote_span: Span


@dataclass(frozen=True)
class ContextComparison:
    presentation: Presentation
    scope_relation: ScopeRelationEvidence
    evidence: Citation


@dataclass(frozen=True)
class ContextFinding:
    integrity: str
    reason: str
    rule: ContextRule | None = None
    explanation: str | None = None
    presentation_span: Span | None = None
    evidence_span: Span | None = None
    observed_scope: str | None = None
    reference_scope: str | None = None
    interpretation_limit: str = "EXPLANATORY_ONLY_EXTERNAL_AUTHENTICITY_NOT_ESTABLISHED"
