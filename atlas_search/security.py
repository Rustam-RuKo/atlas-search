"""API-key authentication and Redis-backed fixed-window rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any


class APIKeyAuthenticator:
    def __init__(self, keys: list[str]) -> None:
        self.key_hashes = {
            hashlib.sha256(key.encode("utf-8")).digest() for key in keys if key
        }
        if not self.key_hashes:
            raise ValueError("at least one API key is required")

    def authenticate(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        digest = hashlib.sha256(candidate.encode("utf-8")).digest()
        return any(hmac.compare_digest(digest, expected) for expected in self.key_hashes)


class RedisRateLimiter:
    def __init__(self, client: Any, requests: int = 120, window_seconds: int = 60) -> None:
        if requests < 1 or window_seconds < 1:
            raise ValueError("rate limit values must be positive")
        self.client = client
        self.requests = requests
        self.window_seconds = window_seconds

    def allow(self, identity: str, now: float | None = None) -> tuple[bool, int]:
        timestamp = now if now is not None else time.time()
        window = int(timestamp // self.window_seconds)
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
        key = f"atlas:rate:{digest}:{window}"
        count = int(self.client.incr(key))
        if count == 1:
            self.client.expire(key, self.window_seconds + 1)
        return count <= self.requests, max(0, self.requests - count)
