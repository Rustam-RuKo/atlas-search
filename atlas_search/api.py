"""FastAPI application exposing AtlasSearch over HTTP."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from .cache import RedisSearchCache
from .engine import SearchEngine
from .models import Document, SearchFilters
from .snapshots import IndexSnapshotStore, InvalidSnapshotError
from .storage import JSONDocumentStore, PostgreSQLDocumentStore

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "documents.json"
DATA_PATH = Path(os.getenv("ATLAS_SEARCH_DATA", str(DEFAULT_DATA_PATH)))
DEFAULT_SNAPSHOT_PATH = DEFAULT_DATA_PATH.with_name("index-snapshot.json")
DATABASE_URL = os.getenv(
    "ATLAS_SEARCH_DATABASE_URL",
    "postgresql://atlas:atlas@localhost:5432/atlas_search",
)
SNAPSHOT_PATH = Path(os.getenv("ATLAS_SEARCH_SNAPSHOT", str(DEFAULT_SNAPSHOT_PATH)))
REDIS_URL = os.getenv("ATLAS_SEARCH_REDIS_URL")
logger = logging.getLogger(__name__)


class DocumentSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    university: str = Field(min_length=1, max_length=200)
    program: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=10_000)
    city: str = Field(min_length=1, max_length=100)
    language: str = Field(min_length=1, max_length=100)
    degree: str = Field(min_length=1, max_length=100)
    tuition_usd: int | None = Field(default=None, ge=0)
    scholarship_available: bool = False
    university_type: str = Field(default="Unknown", max_length=100)

    def to_document(self) -> Document:
        return Document(**self.model_dump())


class SearchResultSchema(BaseModel):
    document: DocumentSchema
    score: float
    matched_terms: list[str]
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rerank_score: float = 0.0


class SearchResponseSchema(BaseModel):
    query: str
    total_returned: int
    processing_time_ms: float
    did_you_mean: str | None
    cache_hit: bool = False
    results: list[SearchResultSchema]


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = PostgreSQLDocumentStore(DATABASE_URL)
    store.initialize()
    store.seed_if_empty(JSONDocumentStore(DATA_PATH).load())
    engine = SearchEngine()
    revision = store.revision()
    snapshots = IndexSnapshotStore(SNAPSHOT_PATH)
    try:
        snapshot_metadata = snapshots.load(engine, revision)
    except InvalidSnapshotError:
        engine.rebuild(store.load())
        snapshot_metadata = snapshots.save(engine, revision)
    app.state.store = store
    app.state.engine = engine
    app.state.revision = revision
    app.state.snapshots = snapshots
    app.state.snapshot_metadata = snapshot_metadata
    app.state.cache = RedisSearchCache.from_url(REDIS_URL) if REDIS_URL else None
    app.state.mutation_lock = Lock()
    yield


app = FastAPI(
    title="AtlasSearch API",
    version="1.0.0",
    description="Explainable university-program search using field-weighted BM25.",
    lifespan=lifespan,
)


def get_engine(request: Request) -> SearchEngine:
    return request.app.state.engine


def save_snapshot(request: Request) -> None:
    try:
        request.app.state.snapshot_metadata = request.app.state.snapshots.save(
            get_engine(request), request.app.state.revision
        )
    except OSError:
        logger.exception("Unable to persist index snapshot; PostgreSQL remains authoritative")


@app.get("/health")
def health(request: Request) -> dict[str, int | str]:
    return {
        "status": "ok",
        "documents": get_engine(request).document_count,
        "source_revision": request.app.state.revision,
        "snapshot_checksum": request.app.state.snapshot_metadata.checksum,
    }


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
    match_all: bool = False,
    mode: str = Query(default="hybrid", pattern="^(bm25|vector|hybrid)$"),
) -> SearchResponseSchema:
    engine = get_engine(request)
    filters = SearchFilters(
        city=city,
        language=language,
        degree=degree,
        max_tuition_usd=max_tuition_usd,
        scholarship_available=scholarship_available,
        university_type=university_type,
    )
    started = perf_counter()
    normalized_filters = {
        key: engine.tokenizer.normalize(value) if isinstance(value, str) else value
        for key, value in asdict(filters).items()
    }
    cache_parameters = {
        "query": engine.tokenizer.normalize(q),
        "filters": normalized_filters,
        "limit": limit,
        "offset": offset,
        "match_all": match_all,
        "mode": mode,
    }
    cache = request.app.state.cache
    cache_hit = False
    results = None
    if cache is not None:
        try:
            results = cache.get(request.app.state.revision, cache_parameters)
            cache_hit = results is not None
        except Exception:
            logger.exception("Redis cache read failed")
    if results is None:
        results = engine.search(
            q,
            filters=filters,
            limit=limit,
            offset=offset,
            match_all=match_all,
            mode=mode,
        )
        if cache is not None:
            try:
                cache.record(request.app.state.revision, cache_parameters, results)
            except Exception:
                logger.exception("Redis cache write failed")
    elapsed_ms = (perf_counter() - started) * 1_000

    return SearchResponseSchema(
        query=q,
        total_returned=len(results),
        processing_time_ms=round(elapsed_ms, 3),
        did_you_mean=engine.suggest_query(q),
        cache_hit=cache_hit,
        results=[
            SearchResultSchema(
                document=DocumentSchema.model_validate(result.document),
                score=round(result.score, 6),
                matched_terms=list(result.matched_terms),
                bm25_score=round(result.bm25_score, 6),
                vector_score=round(result.vector_score, 6),
                rerank_score=round(result.rerank_score, 6),
            )
            for result in results
        ],
    )


@app.get("/autocomplete", response_model=list[str])
def autocomplete(
    request: Request,
    prefix: str = Query(min_length=1, max_length=100),
    limit: int = Query(default=5, ge=1, le=20),
) -> list[str]:
    return get_engine(request).suggest(prefix, limit=limit)


@app.post("/documents", response_model=DocumentSchema, status_code=status.HTTP_201_CREATED)
def add_document(request: Request, document: DocumentSchema) -> DocumentSchema:
    source = document.to_document()
    with request.app.state.mutation_lock:
        request.app.state.revision = request.app.state.store.upsert(source)
        get_engine(request).add_document(source)
        save_snapshot(request)
    return document


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(request: Request, document_id: int) -> Response:
    with request.app.state.mutation_lock:
        removed, revision = request.app.state.store.delete(document_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Document not found")
        request.app.state.revision = revision
        get_engine(request).remove_document(document_id)
        save_snapshot(request)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/index/rebuild")
def rebuild_index(request: Request) -> dict[str, int | str]:
    with request.app.state.mutation_lock:
        engine = get_engine(request)
        engine.rebuild(request.app.state.store.load())
        request.app.state.revision = request.app.state.store.revision()
        save_snapshot(request)
    return {
        "status": "rebuilt",
        "documents": engine.document_count,
        "source_revision": request.app.state.revision,
    }
