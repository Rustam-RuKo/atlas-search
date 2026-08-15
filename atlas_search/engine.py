"""High-level AtlasSearch orchestration."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from threading import RLock
from typing import Any

from .autocomplete import AutocompleteTrie
from .bm25 import BM25Ranker
from .index import InvertedIndex
from .models import Document, SearchFilters, SearchResult
from .reranking import LinearReranker, RankingFeatures
from .spelling import SpellingCorrector
from .tokenizer import MultilingualTokenizer, Tokenizer
from .vector import SemanticHasher, VectorIndex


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
        self.vector_index = VectorIndex(SemanticHasher(self.tokenizer))
        self.reranker = LinearReranker()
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

    def _document_term_frequencies(self, document: Document) -> Counter[str]:
        frequencies: Counter[str] = Counter()
        for text in document.searchable_fields().values():
            frequencies.update(self.tokenizer.tokenize(text))
        return frequencies

    def add_document(self, document: Document) -> None:
        with self._lock:
            old_document = self.index.documents.get(document.id)
            if old_document is not None:
                self.autocomplete.remove(old_document.program)
                self.autocomplete.remove(old_document.university)
                self.spelling.remove_terms(self._document_term_frequencies(old_document))
            self.index.add_document(document)
            self.vector_index.add_document(document)
            self.autocomplete.insert(document.program)
            self.autocomplete.insert(document.university)
            self.spelling.add_terms(self._document_term_frequencies(document))

    def remove_document(self, document_id: int) -> bool:
        with self._lock:
            document = self.index.documents.get(document_id)
            removed = self.index.remove_document(document_id)
            if removed:
                self.vector_index.remove_document(document_id)
                if document is not None:
                    self.autocomplete.remove(document.program)
                    self.autocomplete.remove(document.university)
                    self.spelling.remove_terms(self._document_term_frequencies(document))
            return removed

    def rebuild(self, documents: Iterable[Document]) -> None:
        with self._lock:
            self.index.rebuild(documents)
            self.vector_index.rebuild(self.index.documents.values())
            self._rebuild_helpers()

    def export_index_state(self) -> dict[str, Any]:
        with self._lock:
            return self.index.export_state()

    def import_index_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self.index.import_state(state)
            self.vector_index.rebuild(self.index.documents.values())
            self._rebuild_helpers()

    def search(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        limit: int = 10,
        offset: int = 0,
        match_all: bool = False,
        mode: str = "hybrid",
    ) -> list[SearchResult]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if offset < 0:
            raise ValueError("offset cannot be negative")
        if mode not in {"bm25", "vector", "hybrid"}:
            raise ValueError("mode must be bm25, vector, or hybrid")

        terms = self.tokenizer.unique_terms(query)
        if not terms:
            return []

        with self._lock:
            bm25_candidate_ids = self.index.candidate_documents(
                terms, match_all=match_all
            )
            bm25_scores = self.ranker.score(self.index, terms, bm25_candidate_ids)
            vector_scores = self.vector_index.search(
                query,
                limit=max(100, (offset + limit) * 10),
            )
            if mode == "bm25" or match_all:
                candidate_ids = set(bm25_scores)
            elif mode == "vector":
                candidate_ids = set(vector_scores)
            else:
                candidate_ids = set(bm25_scores) | set(vector_scores)
            if filters is not None:
                candidate_ids = {
                    document_id
                    for document_id in candidate_ids
                    if filters.matches(self.index.documents[document_id])
                }

            maximum_bm25 = max(bm25_scores.values(), default=1.0)
            maximum_vector = max(vector_scores.values(), default=1.0)
            scores: dict[int, float] = {}
            rerank_scores: dict[int, float] = {}
            query_term_set = set(terms)
            normalized_query = self.tokenizer.normalize(query)
            for document_id in candidate_ids:
                document = self.index.documents[document_id]
                bm25_score = bm25_scores.get(document_id, 0.0)
                vector_score = vector_scores.get(document_id, 0.0)
                if mode == "bm25":
                    final_score = bm25_score
                elif mode == "vector":
                    final_score = vector_score
                else:
                    title_terms = set(self.tokenizer.tokenize(document.program))
                    features = RankingFeatures(
                        bm25=bm25_score / maximum_bm25,
                        vector=vector_score / maximum_vector,
                        title_coverage=(
                            len(query_term_set & title_terms) / len(query_term_set)
                            if query_term_set else 0.0
                        ),
                        phrase_match=float(
                            bool(normalized_query)
                            and normalized_query in self.tokenizer.normalize(document.program)
                        ),
                    )
                    final_score = self.reranker.score(features)
                    rerank_scores[document_id] = final_score
                scores[document_id] = final_score
            ranked_ids = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))

            return [
                SearchResult(
                    document=self.index.documents[document_id],
                    score=scores[document_id],
                    matched_terms=self.index.matched_terms(document_id, terms),
                    bm25_score=bm25_scores.get(document_id, 0.0),
                    vector_score=vector_scores.get(document_id, 0.0),
                    rerank_score=rerank_scores.get(document_id, 0.0),
                )
                for document_id in ranked_ids[offset : offset + limit]
            ]

    def train_reranker(
        self,
        judgments: Mapping[str, Mapping[int, float]],
        *,
        epochs: int = 100,
    ) -> int:
        examples: list[tuple[RankingFeatures, float]] = []
        with self._lock:
            for query, grades in judgments.items():
                terms = self.tokenizer.unique_terms(query)
                candidates = self.index.candidate_documents(terms)
                bm25_scores = self.ranker.score(self.index, terms, candidates)
                vector_scores = self.vector_index.search(query, limit=max(100, len(grades) * 5))
                maximum_bm25 = max(bm25_scores.values(), default=1.0)
                maximum_vector = max(vector_scores.values(), default=1.0)
                for document_id, grade in grades.items():
                    document = self.index.documents.get(document_id)
                    if document is None:
                        continue
                    title_terms = set(self.tokenizer.tokenize(document.program))
                    examples.append(
                        (
                            RankingFeatures(
                                bm25=bm25_scores.get(document_id, 0.0) / maximum_bm25,
                                vector=vector_scores.get(document_id, 0.0) / maximum_vector,
                                title_coverage=(
                                    len(set(terms) & title_terms) / len(terms) if terms else 0.0
                                ),
                                phrase_match=float(
                                    self.tokenizer.normalize(query)
                                    in self.tokenizer.normalize(document.program)
                                ),
                            ),
                            grade,
                        )
                    )
            self.reranker.fit(examples, epochs=epochs)
        return len(examples)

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
