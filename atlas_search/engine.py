"""High-level AtlasSearch orchestration."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any
from threading import RLock

from .autocomplete import AutocompleteTrie
from .bm25 import BM25Ranker
from .index import InvertedIndex
from .models import Document, SearchFilters, SearchResult
from .spelling import SpellingCorrector
from .tokenizer import MultilingualTokenizer, Tokenizer


class SearchEngine:
    """Thread-safe facade over indexing, ranking, filtering, and suggestions."""

    def __init__(
        self,
        *,
        tokenizer: Tokenizer | None = None,
        field_weights: Mapping[str, float] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.tokenizer = tokenizer or MultilingualTokenizer()
        self.index = InvertedIndex(self.tokenizer)
        self.ranker = BM25Ranker(k1=k1, b=b, field_weights=field_weights)
        self.autocomplete = AutocompleteTrie()
        self.spelling = SpellingCorrector()
        self._lock = RLock()

    @property
    def document_count(self) -> int:
        return len(self.index.documents)

    def _rebuild_helpers(self) -> None:
        self.autocomplete.clear()
        for document in self.index.documents.values():
            self.autocomplete.insert(document.program)
            self.autocomplete.insert(document.university)

        frequencies = {
            term: self.index.aggregate_term_frequency(term)
            for term in self.index.vocabulary
        }
        self.spelling.update(frequencies)

    def add_document(self, document: Document) -> None:
        with self._lock:
            self.index.add_document(document)
            self._rebuild_helpers()

    def remove_document(self, document_id: int) -> bool:
        with self._lock:
            removed = self.index.remove_document(document_id)
            if removed:
                self._rebuild_helpers()
            return removed

    def rebuild(self, documents: Iterable[Document]) -> None:
        with self._lock:
            self.index.rebuild(documents)
            self._rebuild_helpers()

    def export_index_state(self) -> dict[str, Any]:
        with self._lock:
            return self.index.export_state()

    def import_index_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self.index.import_state(state)
            self._rebuild_helpers()

    def search(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        limit: int = 10,
        offset: int = 0,
        match_all: bool = False,
    ) -> list[SearchResult]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if offset < 0:
            raise ValueError("offset cannot be negative")

        terms = self.tokenizer.unique_terms(query)
        if not terms:
            return []

        with self._lock:
            candidate_ids = self.index.candidate_documents(
                terms, match_all=match_all
            )
            if filters is not None:
                candidate_ids = {
                    document_id
                    for document_id in candidate_ids
                    if filters.matches(self.index.documents[document_id])
                }

            scores = self.ranker.score(self.index, terms, candidate_ids)
            ranked_ids = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))

            return [
                SearchResult(
                    document=self.index.documents[document_id],
                    score=scores[document_id],
                    matched_terms=self.index.matched_terms(document_id, terms),
                )
                for document_id in ranked_ids[offset : offset + limit]
            ]

    def suggest(self, prefix: str, *, limit: int = 5) -> list[str]:
        with self._lock:
            return self.autocomplete.suggest(prefix, limit=limit)

    def suggest_query(self, query: str, *, max_distance: int = 2) -> str | None:
        terms = self.tokenizer.tokenize(query)
        if not terms:
            return None
        with self._lock:
            return self.spelling.suggest_query(terms, max_distance=max_distance)

    def documents(self) -> list[Document]:
        with self._lock:
            return sorted(self.index.documents.values(), key=lambda document: document.id)
