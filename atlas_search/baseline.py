"""Deliberately simple linear-scan baseline for performance comparisons."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

from .bm25 import DEFAULT_FIELD_WEIGHTS
from .models import Document
from .tokenizer import Tokenizer


def linear_search(
    documents: Iterable[Document],
    query: str,
    *,
    tokenizer: Tokenizer | None = None,
    field_weights: Mapping[str, float] | None = None,
    limit: int = 10,
) -> list[tuple[Document, float]]:
    """Scan every document and rank by weighted query-term occurrence.

    This is intentionally O(number_of_documents * text_per_document). It is
    kept as a correctness and performance baseline for the inverted index.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    active_tokenizer = tokenizer or Tokenizer()
    weights = dict(field_weights or DEFAULT_FIELD_WEIGHTS)
    query_terms = set(active_tokenizer.tokenize(query))
    if not query_terms:
        return []

    scores: list[tuple[Document, float]] = []
    for document in documents:
        score = 0.0
        for field, text in document.searchable_fields().items():
            frequencies = Counter(active_tokenizer.tokenize(text))
            score += weights.get(field, 1.0) * sum(
                frequencies.get(term, 0) for term in query_terms
            )
        if score > 0:
            scores.append((document, score))

    return sorted(scores, key=lambda item: (-item[1], item[0].id))[:limit]

