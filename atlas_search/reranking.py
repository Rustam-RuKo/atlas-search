"""Small explainable learning-to-rank model for hybrid retrieval."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RankingFeatures:
    bm25: float
    vector: float
    title_coverage: float
    phrase_match: float

    def values(self) -> tuple[float, ...]:
        return (self.bm25, self.vector, self.title_coverage, self.phrase_match)


class LinearReranker:
    """Pointwise logistic reranker trainable from graded relevance judgments."""

    def __init__(self, weights: Iterable[float] = (1.2, 1.0, 0.8, 0.5)) -> None:
        self.weights = list(weights)
        if len(self.weights) != 4:
            raise ValueError("reranker requires four weights")
        self.bias = 0.0

    def score(self, features: RankingFeatures) -> float:
        return self.bias + sum(
            weight * value for weight, value in zip(self.weights, features.values(), strict=True)
        )

    def fit(
        self,
        examples: Iterable[tuple[RankingFeatures, float]],
        *,
        epochs: int = 100,
        learning_rate: float = 0.05,
    ) -> None:
        training = list(examples)
        if not training:
            raise ValueError("at least one training example is required")
        for _ in range(epochs):
            for features, grade in training:
                target = max(0.0, min(1.0, grade / 3.0))
                raw = max(-30.0, min(30.0, self.score(features)))
                error = (1.0 / (1.0 + math.exp(-raw))) - target
                for index, value in enumerate(features.values()):
                    self.weights[index] -= learning_rate * error * value
                self.bias -= learning_rate * error
