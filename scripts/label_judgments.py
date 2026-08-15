"""Human-in-the-loop CLI for producing auditable graded relevance judgments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlas_search import Document, SearchEngine


def load_documents(path: Path) -> list[Document]:
    documents = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            documents.append(Document.from_dict(item))
    return documents


def label(corpus: Path, queries_path: Path, output: Path, assessor: str) -> None:
    engine = SearchEngine()
    engine.rebuild(load_documents(corpus))
    queries = [line.strip() for line in queries_path.read_text(encoding="utf-8").splitlines()]
    existing = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    for query in queries:
        if query in existing:
            continue
        pooled = {}
        for mode in ("bm25", "vector", "hybrid"):
            for result in engine.search(query, limit=10, mode=mode):
                pooled[result.document.id] = result
        results = sorted(
            pooled.values(), key=lambda result: (-result.score, result.document.id)
        )
        print(f"\nQUERY: {query}")
        grades = {}
        for rank, result in enumerate(results, start=1):
            print(f"{rank:2}. [{result.document.id}] {result.document.program}")
            while True:
                grade = input("grade 0-3 (q to stop): ").strip().lower()
                if grade == "q":
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n")
                    return
                if grade in {"0", "1", "2", "3"}:
                    grades[str(result.document.id)] = int(grade)
                    break
        existing[query] = {"assessor": assessor, "grades": grades}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/judgments/manual.json"))
    parser.add_argument("--assessor", required=True)
    arguments = parser.parse_args()
    label(arguments.corpus, arguments.queries, arguments.output, arguments.assessor)
