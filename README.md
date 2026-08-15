# AtlasSearch Distributed

AtlasSearch is an explainable multilingual search platform for Kallisto. It combines a
field-aware inverted index and BM25 with a separately indexed semantic-vector retrieval path,
then applies a trainable linear reranker. The production topology exposes an authenticated
FastAPI gateway that fans queries out to independently snapshotted search shards.

The bundled ten university records are illustrative. Production-scale experiments use a
reproducible 60,000-document English, Russian, and Uzbek Wikipedia corpus.

## Capabilities

- English, Russian, and Uzbek analysis with Unicode and apostrophe normalization
- Field-weighted BM25 and sparse semantic-vector retrieval
- Hybrid candidate fusion and a trainable relevance reranker
- Trie autocomplete and BK-tree spelling correction
- PostgreSQL as the authoritative document store
- Incremental document upsert/delete without rebuilding the inverted or vector indexes
- Revisioned, atomic index snapshots protected by SHA-256 checksums
- Revision-scoped Redis caching and Redis-backed rate limiting
- Two independently deployed index shards with parallel gateway fan-out
- External API-key and internal service-key authentication
- OpenTelemetry traces and metrics, Prometheus scraping, and structured JSON logs
- Docker Compose, GitHub Actions, relevance evaluation, and concurrent Locust tests

## Architecture

```text
                         +--------------------+
client -- API key ------>| FastAPI gateway    |----> Redis cache/rate limit
                         | parallel fan-out   |
                         +---------+----------+
                                   |
                      +------------+------------+
                      |                         |
             +--------v---------+      +--------v---------+
             | search shard 0   |      | search shard 1   |
             | BM25 + vectors   |      | BM25 + vectors   |
             | snapshot v/check |      | snapshot v/check |
             +--------+---------+      +--------+---------+
                      |                         |
                      +------------+------------+
                                   |
                             PostgreSQL
                         authoritative documents
```

Documents are assigned by `document_id % shard_count`. Searches execute concurrently across
nodes and are merged deterministically by the gateway. Mutations commit to PostgreSQL first and
are routed only to the owning shard. A failed node can reconstruct its state from PostgreSQL.

## Retrieval modes

Every search accepts `mode=bm25`, `mode=vector`, or `mode=hybrid`.

- `bm25` is the basic lexical baseline over field postings.
- `vector` uses normalized sparse semantic hashes, character features, and shared multilingual
  concepts through a separately maintained vector postings index.
- `hybrid` combines normalized lexical and vector features with title coverage and phrase-match
  features in a trainable linear reranker.

The vector interface is dependency-light and deterministic. A neural encoder can replace
`SemanticHasher` without changing the gateway, shard, or evaluation contracts.

## Quick start

Python 3.11 or newer and Docker Desktop are required.

```bash
python -m venv .venv
python -m pip install -e ".[api,production,dev,loadtest]"
python -m unittest discover -s tests -v
docker compose up --build
```

Services:

- Gateway and OpenAPI: `http://localhost:8000/docs`
- Prometheus: `http://localhost:9090`
- PostgreSQL and Redis are internal to the Compose network

The local development API key is `local-development-key`. Replace both external and internal
keys before exposing the stack outside a developer machine.

```bash
curl -H "X-API-Key: local-development-key" \
  "http://localhost:8000/search?q=computer%20science&mode=hybrid"
```

## Public multilingual corpus

The corpus builder reads the processed `wikimedia/wikipedia` snapshot on Hugging Face, which is
derived from Wikimedia dumps. Its license is CC BY-SA 3.0 and GFDL. It keeps source URLs and IDs
for provenance, limits article text deterministically, writes resumable batches, and produces a
manifest beside the ignored JSONL artifact.

```bash
python scripts/prepare_wikipedia.py \
  --per-language 20000 \
  --output data/public/wikipedia-60000.jsonl
```

This produces 20,000 documents each for English, Russian, and Uzbek. Large corpus JSONL files are
ignored by Git; builders, manifests, commands, and compact measurement reports are versioned.

To import the corpus into a running PostgreSQL service:

```bash
python scripts/import_corpus.py data/public/wikipedia-60000.jsonl \
  --database-url postgresql://atlas:atlas@localhost:5432/atlas_search
```

## Human relevance judgments

`data/judgments/queries.txt` contains more than 100 English, Russian, and Uzbek query tasks. The
labeling CLI pools the top ten candidates from BM25, vector, and hybrid retrieval, then records an
assessor identity plus grades from 0 to 3.

```bash
python scripts/label_judgments.py \
  --corpus data/public/wikipedia-60000.jsonl \
  --queries data/judgments/queries.txt \
  --output data/judgments/manual.json \
  --assessor "YOUR_NAME"
```

The production evaluator refuses fewer than 100 judged queries unless
`--allow-incomplete` is explicitly used. Every fifth query trains the reranker; the remaining
queries are held out for BM25, vector, and hybrid Precision@10, MRR, and NDCG@10 comparisons.

For automated pipeline regression only, `scripts/generate_silver_judgments.py` can derive
title-overlap qrels. These are explicitly tagged as non-human and must not be reported as manual
relevance judgments.

```bash
python evaluate_public.py \
  --corpus data/public/wikipedia-60000.jsonl \
  --judgments data/judgments/manual.json
```

## Performance measurement

The public-corpus benchmark records indexing wall time, process working-set memory, p50/p95/p99,
linear-scan/BM25/vector/hybrid latency, and throughput with 1, 8, and 32 concurrent clients.

```bash
python benchmark_public.py \
  --corpus data/public/wikipedia-60000.jsonl \
  --documents 60000 \
  --iterations 200
```

For HTTP-level distributed testing:

```bash
locust -f locustfile.py --host http://localhost:8000 --headless \
  --users 50 --spawn-rate 10 --run-time 2m \
  --csv reports/locust
```

Do not copy performance or relevance values from another computer. Preserve the report files,
hardware context, corpus manifest, commit hash, and exact command used.

### Measured local results

The checked-in reports were measured on Windows 11 with an Intel64 Family 6 Model 186 CPU,
Python 3.13.3, 60,000 Wikipedia documents, and 111 multilingual queries. Descriptions were capped
at 600 characters for this reproducible run.

| Mode | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| Linear scan (10 queries) | 4,468.29 ms | 5,145.70 ms | 5,145.70 ms |
| BM25 | 72.23 ms | 113.66 ms | 134.52 ms |
| Vector | 64.47 ms | 99.94 ms | 127.79 ms |
| Hybrid + reranker | 72.21 ms | 120.58 ms | 194.03 ms |

Indexing took 57.71 seconds and added 1,399.47 MiB to the process working set. One hundred
incremental in-memory upserts averaged 1.31 ms (762.25 documents/second). A 50-client,
30-second Locust run against two 30,005-document shards produced 99.64 aggregate requests/second
with zero failures; aggregate p50/p95/p99 were 66/1,400/5,400 ms.

The silver-label held-out evaluation (88 of 111 queries) measured hybrid P@10 0.4807, MRR 0.8024,
and NDCG@10 0.7613. These are automatic title-overlap labels, not human judgments; use the
labeling workflow above before making human-relevance claims.

## API

Search:

```http
GET /search?q=software+engineering&mode=hybrid&limit=10
X-API-Key: local-development-key
```

Incremental upsert:

```http
POST /documents
X-API-Key: local-development-key
Content-Type: application/json

{
  "id": 11,
  "university": "Example University",
  "program": "Computational Biology",
  "description": "Algorithms and biological data analysis.",
  "city": "Tashkent",
  "language": "English",
  "degree": "Bachelor",
  "tuition_usd": 5000,
  "scholarship_available": true,
  "university_type": "Private"
}
```

The gateway returns BM25, vector, and reranker component scores for explainability. Cache keys
include the complete normalized request and PostgreSQL revision, so writes make old entries
unreachable without a Redis key scan.

## Repository structure

```text
atlas_search/
  gateway.py          authenticated distributed gateway
  node_api.py         internal sharded search-node API
  engine.py           hybrid retrieval orchestration
  index.py            field-aware inverted index
  vector.py           semantic hashing vector index
  reranking.py        trainable linear reranker
  storage.py          PostgreSQL authority
  cache.py            revision-scoped Redis cache
  snapshots.py        atomic versioned snapshots
  security.py         API keys and rate limiting
  observability.py    OpenTelemetry and JSON logging
scripts/
  prepare_wikipedia.py
  import_corpus.py
  label_judgments.py
benchmark_public.py   latency, throughput, indexing, and memory evidence
evaluate_public.py    held-out three-mode relevance evaluation
locustfile.py         concurrent distributed API workload
```

## Consistency and limitations

- PostgreSQL is authoritative; shard indexes, snapshots, and Redis are derived state.
- Gateway-to-shard mutation delivery is synchronous. A production multi-region deployment should
  replace it with a transactional outbox and replayable event stream.
- Sharding is deterministic but currently has no replica placement or automatic shard rebalancing.
- The built-in semantic hasher is transparent and fast, but a domain-trained multilingual neural
  encoder should replace it when Kallisto has enough relevance data.
- Human judgments cannot be fabricated. The tooling enforces the requested evaluation size, but a
  named human assessor must complete the labeling task before final relevance claims are valid.
