# AtlasSearch

AtlasSearch is an explainable information-retrieval engine written in Python. It indexes
university programs, retrieves candidates through an inverted index, and ranks them with
field-weighted BM25. The important search logic is implemented directly rather than delegated
to Elasticsearch or another hosted search product.

> The bundled university records are illustrative demo data. Verify all admissions information
> against official university sources before using it for real decisions.

## What the project demonstrates

- Language-aware analysis for English, Russian, and Uzbek
- A field-aware inverted index with term frequencies
- Safe insertion, replacement, and deletion by document ID
- BM25 relevance ranking with configurable field weights
- Structured filters for city, language, degree, tuition, scholarship, and university type
- Trie-based autocomplete
- BK-tree edit-distance spelling suggestions
- PostgreSQL as the authoritative document store
- Atomic, versioned index snapshots protected by SHA-256 checksums
- Revision-scoped Redis caching for frequent immutable searches
- A FastAPI interface with validated inputs
- Graded relevance judgments with Precision@10, MRR, and NDCG@10
- Multi-client Locust load tests
- Automated tests, a linear-scan baseline, and a reproducible performance benchmark
- Docker packaging and a GitHub Actions test workflow

## Search pipeline

```text
PostgreSQL -> multilingual analyzer -> field-aware inverted index -> snapshot
                                      |
query -> analyzer -> candidate IDs -> BM25 -> filters -> Redis -> ranked results
```

For each text field, the inverted index stores:

```text
term -> document ID -> term frequency
```

For example:

```python
{
    "computer": {
        1: 2,
        7: 1,
    }
}
```

## Repository structure

```text
atlas_search/
├── __init__.py       Public package interface
├── api.py            FastAPI application
├── autocomplete.py   Trie implementation
├── bm25.py           Field-weighted BM25 ranker
├── engine.py         Search orchestration
├── index.py          Inverted index
├── models.py         Document, filters, and result models
├── cache.py          Revision-scoped Redis result cache
├── snapshots.py      Versioned, checksummed index snapshots
├── spelling.py       BK-tree spelling correction
├── storage.py        PostgreSQL authority and JSON bootstrap store
└── tokenizer.py      English, Russian, and Uzbek analysis

data/documents.json   Illustrative search data
tests/                Automated test suite
benchmark.py          Reproducible micro-benchmark
demo.py               Command-line demonstration
locustfile.py         Concurrent HTTP workload
evaluate.py           Relevance-quality evaluation
```

## Quick start

Python 3.11 or newer is required.

### 1. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install the project

For the core engine only:

```bash
python -m pip install -e .
```

For the API, production services, and development tools:

```bash
python -m pip install -e ".[api,production,dev]"
```

### 3. Run the demonstration

```bash
python demo.py
```

### 4. Run the tests

The tests use the standard-library `unittest` API, so they work even before pytest is installed:

```bash
python -m unittest discover -s tests -v
```

If development dependencies are installed, this also works:

```bash
pytest
```

### 5. Start the complete service

```bash
docker compose up --build
```

This starts PostgreSQL, Redis, and the API. On the first run only, the bundled JSON data is imported
into an empty PostgreSQL database. Every later startup reads PostgreSQL; JSON is never used to
overwrite database changes. Open the interactive documentation at:

```text
http://127.0.0.1:8000/docs
```

For a non-Docker API process, provide the service URLs explicitly:

```bash
ATLAS_SEARCH_DATABASE_URL=postgresql://atlas:atlas@localhost:5432/atlas_search \
ATLAS_SEARCH_REDIS_URL=redis://localhost:6379/0 \
ATLAS_SEARCH_SNAPSHOT=./data/index-snapshot.json \
uvicorn atlas_search.api:app --reload
```

## Persistence and consistency

PostgreSQL stores documents and a monotonic collection revision. The index is a derived read model.
At startup AtlasSearch loads a snapshot only when its source revision matches PostgreSQL and its
SHA-256 checksum verifies. Otherwise it rebuilds from PostgreSQL and atomically replaces the
snapshot. Document writes commit to PostgreSQL first, then update the index and snapshot.

Redis cache keys include the complete normalized request parameters and collection revision. A
query is cached after its second request by default, for five minutes. A write advances the
revision, making every previous cache key unreachable without an expensive key scan. Redis errors
degrade to uncached search rather than making search unavailable.

## Multilingual analysis

The default analyzer detects Cyrillic per token and applies a light Russian stemmer. Latin tokens
use English analysis by default; Uzbek text can use `MultilingualTokenizer(default_language="uzbek")`
for unambiguous suffix handling. Common Uzbek apostrophe variants are normalized. The analyzers use
small, deterministic stop-word and suffix rules, keeping the engine dependency-free and transparent.

## API examples

Search:

```http
GET /search?q=computer+science&city=Hangzhou&language=English&limit=10
```

Search with structured constraints:

```http
GET /search?q=engineering&max_tuition_usd=7000&scholarship_available=true
```

Autocomplete:

```http
GET /autocomplete?prefix=comp&limit=5
```

Add or safely replace a document:

```http
POST /documents
Content-Type: application/json

{
  "id": 11,
  "university": "Example University",
  "program": "Computational Biology",
  "description": "Algorithms, genetics and biological data analysis.",
  "city": "Tashkent",
  "language": "English",
  "degree": "Bachelor",
  "tuition_usd": 5000,
  "scholarship_available": true,
  "university_type": "Private"
}
```

## Why field weighting matters

A query term appearing in the program title should usually matter more than the same term appearing
once in a long description. AtlasSearch combines independent BM25 field scores with these defaults:

| Field | Weight |
|---|---:|
| Program | 4.0 |
| University | 2.5 |
| Description | 1.0 |
| City | 0.8 |
| Language | 0.5 |
| Degree | 0.5 |

The values are configurable when constructing `SearchEngine`.

## BM25

For query term `q` and document `D`, AtlasSearch uses:

```text
IDF(q) * tf(q,D) * (k1 + 1)
-----------------------------------------------
tf(q,D) + k1 * (1 - b + b * |D| / average_dl)
```

The default parameters are `k1=1.5` and `b=0.75`.

- Term frequency rewards repeated relevant terms but eventually saturates.
- Inverse document frequency rewards discriminative terms.
- Length normalization prevents long descriptions from winning only because they contain more words.
- Field weights encode the greater importance of titles and university names.

## Benchmarking

Run a reproducible local micro-benchmark:

```bash
python benchmark.py --documents 10000 --iterations 200
```

It reports indexing time and mean, p50, p95, and p99 query latency. Performance depends on hardware,
Python version, data distribution, and query workload, so do not copy numbers from another machine
into a resume.

The benchmark also runs the deliberately slow linear-scan baseline and reports the measured speedup.

## Relevance evaluation

`data/relevance_judgments.json` contains explicit graded judgments for the sample collection. Run:

```bash
python evaluate.py
```

## Concurrent load testing

Install the load-test extra, start the stack, then run multiple simulated clients:

```bash
python -m pip install -e ".[loadtest]"
locust -f locustfile.py --host http://localhost:8000 --headless \
  --users 50 --spawn-rate 10 --run-time 2m
```

The workload mixes repeated and multilingual searches, structured filters, autocomplete, and
health checks. Repeated queries exercise the Redis frequency threshold and cache-hit path.

## Honest limitations

- Each API process owns an in-memory index; multi-process rollout needs snapshot/revision coordination
  or a rebuild notification after writes.
- The language analyzers use light stemming, not full morphological dictionaries.
- Mutations rebuild autocomplete and spelling helpers. Batch ingestion should use `engine.rebuild()`.
- Redis is an optimization and does not provide correctness or durability.


