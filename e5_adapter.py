"""Fail-closed E5 embedding and ranking adapter.

This module contains no model loading, download, or inference.  A real encoder
may be injected only by an explicitly authorized caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence
import numpy as np


MODEL_NAME = "intfloat/multilingual-e5-base"
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 32
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
FROZEN_E5_TRACK = "frozen_e5_baseline"
FINETUNED_E5_TRACK = "finetuned_e5_improvement"
VALID_E5_TRACKS = (FROZEN_E5_TRACK, FINETUNED_E5_TRACK)


@dataclass(frozen=True)
class E5RetrievalConfig:
    track: str
    model_name: str = MODEL_NAME
    model_revision: str | None = None
    checkpoint_id: str | None = None
    frozen_parameters: bool = True
    query_prefix: str = QUERY_PREFIX
    passage_prefix: str = PASSAGE_PREFIX
    max_length: int = DEFAULT_MAX_LENGTH
    batch_size: int = DEFAULT_BATCH_SIZE
    normalization: str = "l2"
    pooling: str = "mean"
    similarity: str = "cosine"

    def __post_init__(self) -> None:
        if self.track not in VALID_E5_TRACKS:
            raise ValueError("E5 retrieval track must be frozen_e5_baseline or finetuned_e5_improvement")
        if self.track == FROZEN_E5_TRACK and not self.frozen_parameters:
            raise ValueError("Frozen E5 baseline requires frozen parameters")
        if self.track == FINETUNED_E5_TRACK and self.frozen_parameters:
            raise ValueError("Fine-tuned E5 improvement must expose trainable-checkpoint mode")
        if not self.model_revision and not self.checkpoint_id:
            raise ValueError("E5 retrieval config requires a model revision or checkpoint identifier")
        if self.track == FINETUNED_E5_TRACK and not self.checkpoint_id:
            raise ValueError("Fine-tuned E5 retrieval requires a separate checkpoint identifier")


class EncoderBackend(Protocol):
    def encode(self, texts: Sequence[str], kind: str) -> np.ndarray:
        ...

    def spec(self) -> dict:
        ...


@dataclass(frozen=True)
class RankedPassage:
    original_claim: str
    passage_id: str
    passage: str
    source_url: str | None
    source_name: str | None
    provenance: dict
    semantic_similarity: float
    rank: int
    retrieval_status: str
    model_track: str | None = None
    model_name: str | None = None
    model_revision: str | None = None
    checkpoint_id: str | None = None


class E5Adapter:
    def __init__(
        self,
        backend: EncoderBackend | None = None,
        *,
        expected_dimension: int | None = None,
        config: E5RetrievalConfig | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self.backend = backend
        self.expected_dimension = expected_dimension
        self.config = config
        if config is not None:
            max_length = config.max_length
            batch_size = config.batch_size
        self.max_length = max_length
        self.batch_size = batch_size

    def _validate_texts(self, texts: Iterable[str]) -> list[str]:
        values = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in values):
            raise ValueError("E5 inputs must contain non-empty strings")
        return values

    def encode_query(self, claim: str) -> np.ndarray:
        return self._encode([claim], "query")

    def encode_passages(self, passages: Iterable[str]) -> np.ndarray:
        values = self._validate_texts(passages)
        if not values:
            return np.zeros((0, 0), dtype=np.float32)
        return self._encode(values, "passage")

    def encode_batch(self, texts: Iterable[str], kind: str) -> np.ndarray:
        if kind not in {"query", "passage"}:
            raise ValueError("E5 kind must be 'query' or 'passage'")
        return self._encode(list(texts), kind)

    def _encode(self, texts: Sequence[str], kind: str) -> np.ndarray:
        values = self._validate_texts(texts)
        if not values:
            return np.zeros((0, 0), dtype=np.float32)
        if self.backend is None:
            raise RuntimeError("E5 backend unavailable: no authorized model encoder is loaded")
        try:
            vectors = np.asarray(self.backend.encode(values, kind), dtype=np.float32)
        except Exception as exc:
            raise RuntimeError("E5 encoding failed") from exc
        if vectors.ndim != 2 or vectors.shape[0] != len(values):
            raise ValueError("E5 encoder returned an invalid embedding matrix")
        if vectors.shape[1] == 0:
            raise ValueError("E5 encoder returned zero-dimensional embeddings")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(~np.isfinite(vectors)) or np.any(norms == 0):
            raise ValueError("E5 encoder returned invalid embeddings")
        vectors = vectors / np.maximum(norms, np.finfo(np.float32).eps)
        if self.expected_dimension is not None and vectors.shape[1] != self.expected_dimension:
            raise ValueError(
                f"E5 embedding dimension mismatch: expected {self.expected_dimension}, "
                f"got {vectors.shape[1]}"
            )
        return vectors

    def similarity(self, query: np.ndarray, passage: np.ndarray) -> np.ndarray:
        query = np.asarray(query, dtype=np.float32)
        passage = np.asarray(passage, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if passage.ndim == 1:
            passage = passage.reshape(1, -1)
        if query.shape[1] != passage.shape[1]:
            raise ValueError("E5 embedding dimensions do not match")
        if query.shape[0] == 0 or passage.shape[0] == 0:
            return np.zeros((query.shape[0], passage.shape[0]), dtype=np.float32)
        query_norm = np.linalg.norm(query, axis=1, keepdims=True)
        passage_norm = np.linalg.norm(passage, axis=1, keepdims=True)
        if np.any(query_norm == 0) or np.any(passage_norm == 0):
            raise ValueError("E5 similarity cannot use zero vectors")
        return (query / query_norm) @ (passage / passage_norm).T

    def rank(
        self,
        claim: str,
        passages: Sequence[dict],
        *,
        top_k: int = 10,
    ) -> list[RankedPassage]:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim must be a non-empty string")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not passages:
            return []
        texts = [row.get("text") for row in passages]
        encoded_passages = self.encode_passages(texts)
        encoded_claim = self.encode_query(claim)
        scores = self.similarity(encoded_claim, encoded_passages)[0]
        ordering = sorted(range(len(passages)), key=lambda i: (-float(scores[i]), i))
        result = []
        for rank, index in enumerate(ordering[:top_k], 1):
            row = passages[index]
            result.append(RankedPassage(
                original_claim=claim,
                passage_id=str(row.get("passage_id") or row.get("id") or index),
                passage=str(row.get("text") or ""),
                source_url=row.get("source_url") or row.get("url"),
                source_name=row.get("source_name"),
                provenance=dict(row.get("provenance") or {}),
                semantic_similarity=float(scores[index]),
                rank=rank,
                retrieval_status="MATCHED",
                model_track=self.config.track if self.config else None,
                model_name=self.config.model_name if self.config else MODEL_NAME,
                model_revision=(self.config.model_revision if self.config else None),
                checkpoint_id=(self.config.checkpoint_id if self.config else None),
            ))
        return result

    def identification(self) -> dict:
        backend_spec = self.backend.spec() if self.backend is not None and hasattr(self.backend, "spec") else {}
        return {
            "model": MODEL_NAME,
            "revision": (self.config.model_revision if self.config else backend_spec.get("revision")),
            "checkpoint_id": self.config.checkpoint_id if self.config else None,
            "model_track": self.config.track if self.config else None,
            "query_prefix": self.config.query_prefix if self.config else QUERY_PREFIX,
            "passage_prefix": self.config.passage_prefix if self.config else PASSAGE_PREFIX,
            "pooling": self.config.pooling if self.config else "mean",
            "normalization": self.config.normalization if self.config else "l2",
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "expected_dimension": self.expected_dimension,
            "authorization_status": "MODEL_OPERATION_NOT_AUTHORIZED" if self.backend is None else "BACKEND_AVAILABLE",
        }
