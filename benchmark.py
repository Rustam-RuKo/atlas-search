"""Reproducible indexing and search micro-benchmark."""

from __future__ import annotations

import argparse
from statistics import mean
from time import perf_counter

from atlas_search import Document, SearchEngine
from atlas_search.baseline import linear_search

TOPICS = (
    "computer science artificial intelligence algorithms software engineering",
    "molecular biology genetics bioinformatics biotechnology chemistry",
    "business economics finance analytics management marketing",
    "robotics electronics systems physics energy engineering",
)


def create_documents(count: int) -> list[Document]:
    return [
        Document(
            id=index,
            university=f"Benchmark University {index % 250}",
            program=f"Program {index}: {TOPICS[index % len(TOPICS)].split()[0].title()}",
            description=(TOPICS[index % len(TOPICS)] + " research international ") * 2,
            city=("Tashkent", "Suzhou", "Shanghai", "Hangzhou")[index % 4],
            language=("English", "Russian")[index % 2],
            degree=("Bachelor", "Master")[index % 2],
            tuition_usd=3_000 + index % 8_000,
            scholarship_available=index % 3 == 0,
            university_type=("Public", "Private")[index % 2],
        )
        for index in range(1, count + 1)
    ]


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * percent))
    return ordered[index]


def run(document_count: int, iterations: int) -> None:
    engine = SearchEngine()
    documents = create_documents(document_count)

    started = perf_counter()
    engine.rebuild(documents)
    indexing_seconds = perf_counter() - started

    queries = (
        "computer science algorithms",
        "molecular biology",
        "business finance analytics",
        "robotics engineering",
    )
    latencies_ms: list[float] = []
    baseline_latencies_ms: list[float] = []
    for iteration in range(iterations):
        query = queries[iteration % len(queries)]
        started = perf_counter()
        engine.search(query, limit=10, mode="bm25")
        latencies_ms.append((perf_counter() - started) * 1_000)

        started = perf_counter()
        linear_search(documents, query, limit=10)
        baseline_latencies_ms.append((perf_counter() - started) * 1_000)

    print(f"documents:       {document_count:,}")
    print(f"indexing time:   {indexing_seconds:.3f} s")
    print(f"search mean:     {mean(latencies_ms):.3f} ms")
    print(f"search p50:      {percentile(latencies_ms, 0.50):.3f} ms")
    print(f"search p95:      {percentile(latencies_ms, 0.95):.3f} ms")
    print(f"search p99:      {percentile(latencies_ms, 0.99):.3f} ms")
    print(f"linear mean:     {mean(baseline_latencies_ms):.3f} ms")
    print(f"linear p95:      {percentile(baseline_latencies_ms, 0.95):.3f} ms")
    speedup = mean(baseline_latencies_ms) / mean(latencies_ms)
    print(f"mean speedup:    {speedup:.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, default=10_000)
    parser.add_argument("--iterations", type=int, default=200)
    arguments = parser.parse_args()
    run(arguments.documents, arguments.iterations)
