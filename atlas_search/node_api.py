"""Internal sharded search-node API."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response, status
from pydantic import BaseModel

from .api import DocumentSchema, SearchResultSchema
from .engine import SearchEngine
from .models import SearchFilters
from .observability import configure_logging, instrument_fastapi
from .security import APIKeyAuthenticator
from .snapshots import IndexSnapshotStore, InvalidSnapshotError
from .storage import PostgreSQLDocumentStore

DATABASE_URL = os.environ.get(
    "ATLAS_SEARCH_DATABASE_URL", "postgresql://atlas:atlas@localhost:5432/atlas_search"
)
SHARD_ID = int(os.getenv("ATLAS_SHARD_ID", "0"))
SHARD_COUNT = int(os.getenv("ATLAS_SHARD_COUNT", "1"))
SNAPSHOT_PATH = Path(os.getenv("ATLAS_SEARCH_SNAPSHOT", f"/tmp/atlas-shard-{SHARD_ID}.json"))
INTERNAL_KEY = os.getenv("ATLAS_INTERNAL_KEY", "local-internal-key")


class NodeSearchResponse(BaseModel):
    results: list[SearchResultSchema]
    suggestion: str | None


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = PostgreSQLDocumentStore(DATABASE_URL)
    store.initialize()
    revision = store.revision()
    engine = SearchEngine()
    snapshots = IndexSnapshotStore(SNAPSHOT_PATH)
    try:
        snapshots.load(engine, revision)
    except InvalidSnapshotError:
        engine.rebuild(store.load_shard(SHARD_ID, SHARD_COUNT))
        snapshots.save(engine, revision)
    judgments_path = os.getenv("ATLAS_RERANK_JUDGMENTS")
    if judgments_path and Path(judgments_path).exists():
        payload = json.loads(Path(judgments_path).read_text(encoding="utf-8"))
        judgments = {
            query: {int(document_id): float(grade) for document_id, grade in grades.items()}
            for query, grades in payload.items()
        }
        shard_judgments = {
            query: {
                document_id: grade
                for document_id, grade in grades.items()
                if document_id % SHARD_COUNT == SHARD_ID
            }
            for query, grades in judgments.items()
        }
        shard_judgments = {
            query: grades for query, grades in shard_judgments.items() if grades
        }
        if shard_judgments:
            engine.train_reranker(shard_judgments, epochs=50)
    app.state.store = store
    app.state.engine = engine
    app.state.revision = revision
    app.state.snapshots = snapshots
    app.state.lock = Lock()
    app.state.auth = APIKeyAuthenticator([INTERNAL_KEY])
    yield


configure_logging()
app = FastAPI(title=f"AtlasSearch shard {SHARD_ID}", lifespan=lifespan)


def authorize(request: Request, key: str | None) -> None:
    if not request.app.state.auth.authenticate(key):
        raise HTTPException(status_code=401, detail="invalid internal API key")


@app.get("/internal/health")
def health(request: Request) -> dict[str, int | str]:
    return {
        "status": "ok",
        "shard_id": SHARD_ID,
        "shard_count": SHARD_COUNT,
        "documents": request.app.state.engine.document_count,
        "revision": request.app.state.revision,
    }


@app.get("/internal/search", response_model=NodeSearchResponse)
def search(
    request: Request,
    q: str = Query(min_length=1, max_length=300),
    limit: int = Query(default=100, ge=1, le=500),
    mode: str = Query(default="hybrid", pattern="^(bm25|vector|hybrid)$"),
    city: str | None = None,
    language: str | None = None,
    degree: str | None = None,
    max_tuition_usd: int | None = Query(default=None, ge=0),
    scholarship_available: bool | None = None,
    university_type: str | None = None,
    x_atlas_internal_key: str | None = Header(default=None),
) -> NodeSearchResponse:
    authorize(request, x_atlas_internal_key)
    engine = request.app.state.engine
    started = perf_counter()
    results = engine.search(
        q,
        filters=SearchFilters(
            city=city,
            language=language,
            degree=degree,
            max_tuition_usd=max_tuition_usd,
            scholarship_available=scholarship_available,
            university_type=university_type,
        ),
        limit=limit,
        mode=mode,
    )
    elapsed_ms = (perf_counter() - started) * 1000
    request.app.state.search_requests.add(1, {"mode": mode, "shard": str(SHARD_ID)})
    request.app.state.search_latency.record(elapsed_ms, {"mode": mode})
    return NodeSearchResponse(
        results=[
            SearchResultSchema(
                document=DocumentSchema.model_validate(result.document),
                score=result.score,
                matched_terms=list(result.matched_terms),
                bm25_score=result.bm25_score,
                vector_score=result.vector_score,
                rerank_score=result.rerank_score,
            )
            for result in results
        ],
        suggestion=engine.suggest_query(q),
    )


@app.get("/internal/autocomplete", response_model=list[str])
def autocomplete(
    request: Request,
    prefix: str = Query(min_length=1, max_length=100),
    limit: int = Query(default=10, ge=1, le=50),
    x_atlas_internal_key: str | None = Header(default=None),
) -> list[str]:
    authorize(request, x_atlas_internal_key)
    return request.app.state.engine.suggest(prefix, limit=limit)


@app.put("/internal/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def upsert_document(
    request: Request,
    document_id: int,
    document: DocumentSchema,
    revision: int = Query(ge=0),
    x_atlas_internal_key: str | None = Header(default=None),
) -> Response:
    authorize(request, x_atlas_internal_key)
    if document.id != document_id or document_id % SHARD_COUNT != SHARD_ID:
        raise HTTPException(status_code=409, detail="document does not belong to this shard")
    with request.app.state.lock:
        request.app.state.engine.add_document(document.to_document())
        request.app.state.revision = revision
        request.app.state.snapshots.save(request.app.state.engine, revision)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.delete("/internal/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    request: Request,
    document_id: int,
    revision: int = Query(ge=0),
    x_atlas_internal_key: str | None = Header(default=None),
) -> Response:
    authorize(request, x_atlas_internal_key)
    if document_id % SHARD_COUNT != SHARD_ID:
        raise HTTPException(status_code=409, detail="document does not belong to this shard")
    with request.app.state.lock:
        request.app.state.engine.remove_document(document_id)
        request.app.state.revision = revision
        request.app.state.snapshots.save(request.app.state.engine, revision)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


instrument_fastapi(app, f"atlas-search-shard-{SHARD_ID}")
