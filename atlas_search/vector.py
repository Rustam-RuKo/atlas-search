"""Dependency-free multilingual semantic hashing and vector retrieval."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable

from .models import Document
from .tokenizer import Tokenizer

# Cross-language concepts improve recall without translating the entire corpus.
CONCEPTS: tuple[tuple[str, ...], ...] = (
    ("computer", "компьютер", "kompyuter"),
    ("science", "наука", "fan"),
    ("engineering", "инженерия", "muhandislik", "injiniring"),
    ("software", "программное", "dasturiy"),
    ("business", "бизнес", "biznes"),
    ("economics", "экономика", "iqtisod"),
    ("medicine", "медицина", "tibbiyot"),
    ("biology", "биология", "biologiya"),
    ("university", "университет", "universitet"),
    ("education", "образование", "ta'lim"),
)


class SemanticHasher:
    """Create normalized sparse vectors from words, character n-grams, and concepts."""

    def __init__(self, tokenizer: Tokenizer, dimensions: int = 512) -> None:
        if dimensions < 64:
            raise ValueError("dimensions must be at least 64")
        self.tokenizer = tokenizer
        self.dimensions = dimensions
        self.concepts = {
            term: f"concept:{index}"
            for index, terms in enumerate(CONCEPTS)
            for term in terms
        }

    def _dimension(self, feature: str) -> int:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dimensions

    def encode(self, text: str) -> dict[int, float]:
        weights: dict[int, float] = defaultdict(float)
        for position, token in enumerate(self.tokenizer.tokenize(text)):
            features = [(f"word:{token}", 1.0)]
            if token in self.concepts:
                features.append((self.concepts[token], 1.5))
            if position < 12:
                padded = f"^{token}$"
                features.extend(
                    (f"char:{padded[index:index + 3]}", 0.2)
                    for index in range(max(0, len(padded) - 2))
                )
            for feature, weight in features:
                weights[self._dimension(feature)] += weight
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        return {dimension: weight / norm for dimension, weight in weights.items()} if norm else {}


class VectorIndex:
    """Sparse cosine index using dimension postings for candidate generation."""

    def __init__(self, hasher: SemanticHasher) -> None:
        self.hasher = hasher
        self.vectors: dict[int, tuple[int, ...]] = {}
        self.postings: dict[int, dict[int, float]] = defaultdict(dict)

    @staticmethod
    def document_text(document: Document) -> str:
        return " ".join(
            (
                document.program,
                document.program,
                document.university,
                document.description[:600],
            )
        )

    def add_document(self, document: Document) -> None:
        self.remove_document(document.id)
        vector = self.hasher.encode(self.document_text(document))
        self.vectors[document.id] = tuple(vector)
        for dimension, weight in vector.items():
            self.postings[dimension][document.id] = weight

    def remove_document(self, document_id: int) -> bool:
        vector = self.vectors.pop(document_id, None)
        if vector is None:
            return False
        for dimension in vector:
            values = self.postings[dimension]
            values.pop(document_id, None)
            if not values:
                del self.postings[dimension]
        return True

    def rebuild(self, documents: Iterable[Document]) -> None:
        self.vectors.clear()
        self.postings.clear()
        for document in documents:
            self.add_document(document)

    def search(
        self,
        query: str,
        *,
        candidate_ids: set[int] | None = None,
        limit: int = 100,
        minimum_score: float = 0.12,
    ) -> dict[int, float]:
        query_vector = self.hasher.encode(query)
        scores: dict[int, float] = defaultdict(float)
        for dimension, query_weight in query_vector.items():
            for document_id, document_weight in self.postings.get(dimension, {}).items():
                if candidate_ids is None or document_id in candidate_ids:
                    scores[document_id] += query_weight * document_weight
        ranked = sorted(
            (document_id for document_id, score in scores.items() if score >= minimum_score),
            key=lambda doc_id: (-scores[doc_id], doc_id),
        )[:limit]
        return {document_id: scores[document_id] for document_id in ranked}
