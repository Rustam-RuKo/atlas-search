"""Redis-backed cache for immutable, revision-scoped search results."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from .models import Document, SearchResult


class RedisSearchCache:
    """Cache only searches that cross a configurable frequency threshold.

    The source revision is part of every key, so entries are immutable and old
    revisions can expire naturally without broad invalidation scans.
    """

    def __init__(
        self,
        client: Any,
        *,
        ttl_seconds: int = 300,
        minimum_hits: int = 2,
        namespace: str = "atlas:search",
    ) -> None:
        if ttl_seconds < 1 or minimum_hits < 1:
            raise ValueError("ttl_seconds and minimum_hits must be positive")
        self.client = client
        self.ttl_seconds = ttl_seconds
        self.minimum_hits = minimum_hits
        self.namespace = namespace

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> RedisSearchCache:
        try:
            import redis
        except ImportError as error:  # pragma: no cover - optional runtime
            raise RuntimeError("Install atlas-search[production] to use Redis") from error
        return cls(redis.Redis.from_url(url, decode_responses=True), **kwargs)

    def _key(self, revision: int, parameters: Mapping[str, Any]) -> str:
        canonical = json.dumps(parameters, sort_keys=True, separators=(",", ":"), default=str)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"{self.namespace}:v{revision}:{digest}"

    def get(self, revision: int, parameters: Mapping[str, Any]) -> list[SearchResult] | None:
        raw = self.client.get(self._key(revision, parameters))
        if raw is None:
            return None
        payload = json.loads(raw)
        return [
            SearchResult(
                document=Document.from_dict(item["document"]),
                score=float(item["score"]),
                matched_terms=tuple(item["matched_terms"]),
                bm25_score=float(item.get("bm25_score", 0.0)),
                vector_score=float(item.get("vector_score", 0.0)),
                rerank_score=float(item.get("rerank_score", 0.0)),
            )
            for item in payload
        ]

    def record(
        self,
        revision: int,
        parameters: Mapping[str, Any],
        results: list[SearchResult],
    ) -> bool:
        key = self._key(revision, parameters)
        frequency_key = f"{key}:requests"
        count = int(self.client.incr(frequency_key))
        if count == 1:
            self.client.expire(frequency_key, self.ttl_seconds)
        if count < self.minimum_hits:
            return False
        payload = [
            {
                "document": result.document.to_dict(),
                "score": result.score,
                "matched_terms": list(result.matched_terms),
                "bm25_score": result.bm25_score,
                "vector_score": result.vector_score,
                "rerank_score": result.rerank_score,
            }
            for result in results
        ]
        self.client.setex(
            key,
            self.ttl_seconds,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        )
        return True
