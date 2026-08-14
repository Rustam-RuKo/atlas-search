"""Explainable, field-weighted BM25 ranking."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from .index import InvertedIndex


DEFAULT_FIELD_WEIGHTS: dict[str, float] = {
    "program": 4.0,
    "university": 2.5,
    "description": 1.0,
    "city": 0.8,
    "language": 0.5,
    "degree": 0.5,
}


class BM25Ranker:
    """Calculate BM25 independently per field, then combine weighted scores."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        field_weights: Mapping[str, float] | None = None,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")
        self.k1 = k1
        self.b = b
        self.field_weights = dict(field_weights or DEFAULT_FIELD_WEIGHTS)

    def score(
        self,
        index: InvertedIndex,
        query_terms: Iterable[str],
        candidate_ids: set[int] | None = None,
    ) -> dict[int, float]:
        scores: dict[int, float] = {}
        total_documents = len(index.documents)
        if total_documents == 0:
            return scores

        for term in dict.fromkeys(query_terms):
            for field, field_weight in self.field_weights.items():
                if field_weight <= 0:
                    continue

                postings = index.get_postings(field, term)
                if not postings:
                    continue

                document_frequency = len(postings)
                inverse_document_frequency = math.log(
                    1
                    + (total_documents - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                average_length = index.average_document_length(field)
                if average_length == 0:
                    continue

                for document_id, term_frequency in postings.items():
                    if candidate_ids is not None and document_id not in candidate_ids:
                        continue

                    document_length = index.document_lengths[field][document_id]
                    denominator = term_frequency + self.k1 * (
                        1
                        - self.b
                        + self.b * (document_length / average_length)
                    )
                    term_score = inverse_document_frequency * (
                        term_frequency * (self.k1 + 1)
                    ) / denominator
                    scores[document_id] = scores.get(document_id, 0.0) + (
                        field_weight * term_score
                    )

        return scores

