"""Authenticated FastAPI gateway that fans search out across index shards."""

from __future__ import annotations

import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from time import perf_counter

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import PlainTextResponse

from .api import DocumentSchema, SearchResponseSchema, SearchResultSchema
from .cache import RedisSearchCache
from .models import Document, SearchFilters, SearchResult
from .observability import configure_logging, instrument_fastapi
from .security import APIKeyAuthenticator, RedisRateLimiter
from .storage import PostgreSQLDocumentStore

logger = logging.getLogger(__name__)
DATABASE_URL = os.environ.get(
    "ATLAS_SEARCH_DATABASE_URL", "postgresql://atlas:atlas@localhost:5432/atlas_search"
)
REDIS_URL = os.getenv("ATLAS_SEARCH_REDIS_URL", "redis://localhost:6379/0")
NODE_URLS = tuple(
    value.strip()
    for value in os.getenv("ATLAS_SEARCH_NODES", "http://localhost:8100").split(",")
    if value.strip()
)
INTERNAL_KEY = os.getenv("ATLAS_INTERNAL_KEY", "local-internal-key")
API_KEYS = os.getenv("ATLAS_API_KEYS", "local-development-key").split(",")


@asynccontextmanager
async def lifespan(app: FastAPI):
    import redis

    store = PostgreSQLDocumentStore(DATABASE_URL)
    store.initialize()
    redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    app.state.store = store
    app.state.revision = store.revision()
    app.state.redis = redis_client
    app.state.cache = RedisSearchCache(redis_client)
    app.state.rate_limiter = RedisRateLimiter(
        redis_client,
        requests=int(os.getenv("ATLAS_RATE_LIMIT", "120")),
        window_seconds=60,
    )
    app.state.auth = APIKeyAuthenticator(API_KEYS)
    app.state.http = httpx.Client(timeout=10.0)
    yield
    app.state.http.close()


configure_logging()
app = FastAPI(title="AtlasSearch Distributed Gateway", version="2.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    started = perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    logger.info(
        "request",
        extra={
            "request_id": request_id,
            "duration_ms": round((perf_counter() - started) * 1000, 3),
            "status_code": response.status_code,
        },
    )
    return response


def authorize_and_limit(request: Request, key: str | None) -> None:
    if not request.app.state.auth.authenticate(key):
        raise HTTPException(status_code=401, detail="invalid API key")
    allowed, remaining = request.app.state.rate_limiter.allow(key or "")
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={"Retry-After": "60", "X-RateLimit-Remaining": str(remaining)},
        )


def _node_search(request: Request, node: str, parameters: dict) -> dict:
    response = request.app.state.http.get(
        f"{node}/internal/search",
        params=parameters,
        headers={"X-Atlas-Internal-Key": INTERNAL_KEY},
    )
    response.raise_for_status()
    return response.json()


def _node_autocomplete(request: Request, node: str, parameters: dict) -> list[str]:
    response = request.app.state.http.get(
        f"{node}/internal/autocomplete",
        params=parameters,
        headers={"X-Atlas-Internal-Key": INTERNAL_KEY},
    )
    response.raise_for_status()
    return response.json()


def _as_result(item: dict) -> SearchResult:
    return SearchResult(
        document=Document.from_dict(item["document"]),
        score=float(item["score"]),
        matched_terms=tuple(item["matched_terms"]),
        bm25_score=float(item.get("bm25_score", 0.0)),
        vector_score=float(item.get("vector_score", 0.0)),
        rerank_score=float(item.get("rerank_score", 0.0)),
    )


@app.get("/health")
def health(request: Request) -> dict:
    statuses = []
    for node in NODE_URLS:
        try:
            statuses.append(request.app.state.http.get(f"{node}/internal/health").json())
        except httpx.HTTPError as error:
            statuses.append({"status": "unavailable", "node": node, "error": str(error)})
    healthy = all(item.get("status") == "ok" for item in statuses)
    return {"status": "ok" if healthy else "degraded", "nodes": statuses}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> Response:
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/search", response_model=SearchResponseSchema)
def search(
    request: Request,
    q: str = Query(min_length=1, max_length=300),
    city: str | None = None,
    language: str | None = None,
    degree: str | None = None,
    max_tuition_usd: int | None = Query(default=None, ge=0),
    scholarship_available: bool | None = None,
    university_type: str | None = None,
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    mode: str = Query(default="hybrid", pattern="^(bm25|vector|hybrid)$"),
    x_api_key: str | None = Header(default=None),
) -> SearchResponseSchema:
    authorize_and_limit(request, x_api_key)
    filters = SearchFilters(
        city=city,
        language=language,
        degree=degree,
        max_tuition_usd=max_tuition_usd,
        scholarship_available=scholarship_available,
        university_type=university_type,
    )
    parameters = {
        "q": q,
        "limit": min(500, offset + limit),
        "mode": mode,
        **{key: value for key, value in asdict(filters).items() if value is not None},
    }
    cache_parameters = {**parameters, "offset": offset, "requested_limit": limit}
    started = perf_counter()
    cached = request.app.state.cache.get(request.app.state.revision, cache_parameters)
    cache_hit = cached is not None
    suggestion = None
    if cached is None:
        try:
            with ThreadPoolExecutor(max_workers=len(NODE_URLS)) as executor:
                payloads = list(
                    executor.map(lambda node: _node_search(request, node, parameters), NODE_URLS)
                )
        except httpx.HTTPError as error:
            raise HTTPException(status_code=503, detail="search shard unavailable") from error
        merged = [_as_result(item) for payload in payloads for item in payload["results"]]
        merged.sort(key=lambda result: (-result.score, result.document.id))
        cached = merged[offset : offset + limit]
        suggestion = next(
            (payload["suggestion"] for payload in payloads if payload.get("suggestion")), None
        )
        request.app.state.cache.record(
            request.app.state.revision, cache_parameters, cached
        )
    elapsed_ms = (perf_counter() - started) * 1000
    request.app.state.search_requests.add(
        1, {"mode": mode, "cache_hit": str(cache_hit).lower()}
    )
    request.app.state.search_latency.record(elapsed_ms, {"mode": mode})
    return SearchResponseSchema(
        query=q,
        total_returned=len(cached),
        processing_time_ms=round(elapsed_ms, 3),
        did_you_mean=suggestion,
        cache_hit=cache_hit,
        results=[
            SearchResultSchema(
                document=DocumentSchema.model_validate(result.document),
                score=result.score,
                matched_terms=list(result.matched_terms),
                bm25_score=result.bm25_score,
                vector_score=result.vector_score,
                rerank_score=result.rerank_score,
            )
            for result in cached
        ],
    )


@app.get("/autocomplete", response_model=list[str])
def autocomplete(
    request: Request,
    prefix: str = Query(min_length=1, max_length=100),
    limit: int = Query(default=10, ge=1, le=50),
    x_api_key: str | None = Header(default=None),
) -> list[str]:
    authorize_and_limit(request, x_api_key)
    parameters = {"prefix": prefix, "limit": limit}
    try:
        with ThreadPoolExecutor(max_workers=len(NODE_URLS)) as executor:
            payloads = list(
                executor.map(
                    lambda node: _node_autocomplete(request, node, parameters), NODE_URLS
                )
            )
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="search shard unavailable") from error
    return list(dict.fromkeys(term for payload in payloads for term in payload))[:limit]


@app.post("/documents", response_model=DocumentSchema, status_code=status.HTTP_201_CREATED)
def add_document(
    request: Request,
    document: DocumentSchema,
    x_api_key: str | None = Header(default=None),
) -> DocumentSchema:
    authorize_and_limit(request, x_api_key)
    revision = request.app.state.store.upsert(document.to_document())
    target = NODE_URLS[document.id % len(NODE_URLS)]
    response = request.app.state.http.put(
        f"{target}/internal/documents/{document.id}",
        params={"revision": revision},
        json=document.model_dump(),
        headers={"X-Atlas-Internal-Key": INTERNAL_KEY},
    )
    response.raise_for_status()
    request.app.state.revision = revision
    return document


@app.get("/recommendations/{document_id}", response_model=list[SearchResultSchema])
def recommendations(
    request: Request,
    document_id: int,
    limit: int = Query(default=10, ge=1, le=100),
    x_api_key: str | None = Header(default=None),
) -> list[SearchResultSchema]:
    authorize_and_limit(request, x_api_key)
    source = request.app.state.store.get(document_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Document not found")
    parameters = {
        "q": f"{source.program} {source.description[:300]}",
        "limit": min(500, limit + 1),
        "mode": "vector",
    }
    try:
        with ThreadPoolExecutor(max_workers=len(NODE_URLS)) as executor:
            payloads = list(
                executor.map(lambda node: _node_search(request, node, parameters), NODE_URLS)
            )
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="search shard unavailable") from error
    merged = [
        _as_result(item)
        for payload in payloads
        for item in payload["results"]
        if int(item["document"]["id"]) != document_id
    ]
    merged.sort(key=lambda result: (-result.vector_score, result.document.id))
    return [
        SearchResultSchema(
            document=DocumentSchema.model_validate(result.document),
            score=result.score,
            matched_terms=list(result.matched_terms),
            bm25_score=result.bm25_score,
            vector_score=result.vector_score,
            rerank_score=result.rerank_score,
        )
        for result in merged[:limit]
    ]


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    request: Request,
    document_id: int,
    x_api_key: str | None = Header(default=None),
) -> Response:
    authorize_and_limit(request, x_api_key)
    removed, revision = request.app.state.store.delete(document_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found")
    target = NODE_URLS[document_id % len(NODE_URLS)]
    response = request.app.state.http.delete(
        f"{target}/internal/documents/{document_id}",
        params={"revision": revision},
        headers={"X-Atlas-Internal-Key": INTERNAL_KEY},
    )
    response.raise_for_status()
    request.app.state.revision = revision
    return Response(status_code=status.HTTP_204_NO_CONTENT)


instrument_fastapi(app, "atlas-search-gateway")
