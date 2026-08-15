"""Measure baselines and hybrid search on the public multilingual corpus."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle, islice
from pathlib import Path

from atlas_search import Document, SearchEngine
from atlas_search.baseline import linear_search


def memory_mb() -> float:
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        get_process_memory_info.restype = wintypes.BOOL
        if not get_process_memory_info(
            get_current_process(),
            ctypes.byref(counters),
            counters.cb,
        ):
            raise ctypes.WinError()
        return counters.WorkingSetSize / 1024 / 1024
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * quantile))]


def summary(latencies: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(latencies),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
    }


def load_documents(path: Path, limit: int, description_chars: int) -> list[Document]:
    documents = []
    with path.open("r", encoding="utf-8") as file:
        for line in islice(file, limit):
            item = json.loads(line)
            item["description"] = item["description"][:description_chars]
            documents.append(Document.from_dict(item))
    return documents


def measure_engine(
    engine: SearchEngine, queries: list[str], mode: str, iterations: int
) -> dict[str, float]:
    latencies = []
    for query in islice(cycle(queries), iterations):
        started = time.perf_counter()
        engine.search(query, limit=10, mode=mode)
        latencies.append((time.perf_counter() - started) * 1000)
    return summary(latencies)


def measure_concurrency(
    engine: SearchEngine, queries: list[str], clients: int, requests: int
) -> dict[str, float]:
    workload = list(islice(cycle(queries), requests))
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as executor:
        list(executor.map(lambda query: engine.search(query, limit=10), workload))
    elapsed = time.perf_counter() - started
    return {"clients": clients, "requests": requests, "seconds": elapsed, "rps": requests / elapsed}


def run(arguments: argparse.Namespace) -> dict:
    memory_before = memory_mb()
    documents = load_documents(arguments.corpus, arguments.documents, arguments.description_chars)
    memory_after_load = memory_mb()
    engine = SearchEngine()
    started = time.perf_counter()
    engine.rebuild(documents)
    indexing_seconds = time.perf_counter() - started
    memory_after_index = memory_mb()
    queries = [
        line.strip()
        for line in arguments.queries.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = {
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor() or os.getenv("PROCESSOR_IDENTIFIER", "unknown"),
        },
        "corpus": str(arguments.corpus),
        "documents": len(documents),
        "queries": len(queries),
        "description_chars": arguments.description_chars,
        "indexing_seconds": indexing_seconds,
        "memory_mb": {
            "before": memory_before,
            "after_load": memory_after_load,
            "after_index": memory_after_index,
            "index_delta": memory_after_index - memory_after_load,
        },
        "bm25": measure_engine(engine, queries, "bm25", arguments.iterations),
        "hybrid": measure_engine(engine, queries, "hybrid", arguments.iterations),
        "vector": measure_engine(engine, queries, "vector", arguments.iterations),
        "concurrency": [
            measure_concurrency(engine, queries, clients, arguments.concurrent_requests)
            for clients in (1, 8, 32)
        ],
    }
    linear_latencies = []
    for query in queries[: arguments.linear_queries]:
        started = time.perf_counter()
        linear_search(documents, query, limit=10)
        linear_latencies.append((time.perf_counter() - started) * 1000)
    report["linear"] = {**summary(linear_latencies), "queries": len(linear_latencies)}
    incremental_latencies = []
    for index, source in enumerate(documents[:100], start=1):
        item = source.to_dict()
        item["id"] = 9_000_000_000 + index
        started = time.perf_counter()
        engine.add_document(Document.from_dict(item))
        incremental_latencies.append((time.perf_counter() - started) * 1000)
    incremental_summary = summary(incremental_latencies)
    report["incremental_upsert"] = {
        **incremental_summary,
        "documents": len(incremental_latencies),
        "documents_per_second": 1000 / incremental_summary["mean_ms"],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/public/wikipedia-60000.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("data/judgments/queries.txt"))
    parser.add_argument("--documents", type=int, default=60_000)
    parser.add_argument("--description-chars", type=int, default=600)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--linear-queries", type=int, default=10)
    parser.add_argument("--concurrent-requests", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("reports/public-benchmark.json"))
    run(parser.parse_args())
