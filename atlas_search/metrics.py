"""Standard information-retrieval evaluation metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def precision_at_k(
    ranked_ids: Sequence[int], relevant_ids: set[int], k: int
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    retrieved = ranked_ids[:k]
    if not retrieved:
        return 0.0
    return sum(document_id in relevant_ids for document_id in retrieved) / k


def reciprocal_rank(ranked_ids: Sequence[int], relevant_ids: set[int]) -> float:
    for rank, document_id in enumerate(ranked_ids, start=1):
        if document_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(
        (2**relevance - 1) / math.log2(rank + 1)
        for rank, relevance in enumerate(relevances[:k], start=1)
    )


def ndcg_at_k(
    ranked_ids: Sequence[int], relevance_by_id: Mapping[int, float], k: int
) -> float:
    actual = [relevance_by_id.get(document_id, 0.0) for document_id in ranked_ids]
    ideal = sorted(relevance_by_id.values(), reverse=True)
    ideal_dcg = dcg_at_k(ideal, k)
    if ideal_dcg == 0:
        return 0.0
    return dcg_at_k(actual, k) / ideal_dcg


def mean(values: Iterable[float]) -> float:
    collected = list(values)
    return sum(collected) / len(collected) if collected else 0.0

