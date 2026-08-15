"""Evaluate BM25, vector, and trained hybrid modes on human judgments."""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

from atlas_search import Document, SearchEngine
from atlas_search.metrics import mean, ndcg_at_k, precision_at_k, reciprocal_rank


def load_documents(path: Path, limit: int, description_chars: int) -> list[Document]:
    documents = []
    with path.open("r", encoding="utf-8") as file:
        for line in islice(file, limit):
            item = json.loads(line)
            item["description"] = item["description"][:description_chars]
            documents.append(Document.from_dict(item))
    return documents


def load_judgments(path: Path) -> tuple[dict[str, dict[int, float]], set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    judgments = {
        query: {int(document_id): float(grade) for document_id, grade in item["grades"].items()}
        for query, item in payload.items()
    }
    assessors = {str(item["assessor"]) for item in payload.values()}
    return judgments, assessors


def evaluate(engine: SearchEngine, judgments: dict[str, dict[int, float]], mode: str) -> dict:
    precision_values = []
    rr_values = []
    ndcg_values = []
    for query, grades in judgments.items():
        ranked = [result.document.id for result in engine.search(query, limit=10, mode=mode)]
        relevant = {document_id for document_id, grade in grades.items() if grade > 0}
        precision_values.append(precision_at_k(ranked, relevant, 10))
        rr_values.append(reciprocal_rank(ranked, relevant))
        ndcg_values.append(ndcg_at_k(ranked, grades, 10))
    return {
        "queries": len(judgments),
        "precision_at_10": mean(precision_values),
        "mrr": mean(rr_values),
        "ndcg_at_10": mean(ndcg_values),
    }


def main(arguments: argparse.Namespace) -> None:
    judgments, assessors = load_judgments(arguments.judgments)
    if len(judgments) < 100 and not arguments.allow_incomplete:
        raise SystemExit(
            f"only {len(judgments)} judged queries; at least 100 are required "
            "(use --allow-incomplete only for development)"
        )
    engine = SearchEngine()
    engine.rebuild(
        load_documents(arguments.corpus, arguments.documents, arguments.description_chars)
    )
    items = list(judgments.items())
    training = dict(items[::5])
    held_out = dict(item for index, item in enumerate(items) if index % 5 != 0)
    examples = engine.train_reranker(training, epochs=100)
    report = {
        "documents": engine.document_count,
        "assessors": sorted(assessors),
        "training_queries": len(training),
        "held_out_queries": len(held_out),
        "training_examples": examples,
        "bm25": evaluate(engine, held_out, "bm25"),
        "vector": evaluate(engine, held_out, "vector"),
        "hybrid": evaluate(engine, held_out, "hybrid"),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=60_000)
    parser.add_argument("--description-chars", type=int, default=600)
    parser.add_argument("--output", type=Path, default=Path("reports/relevance.json"))
    parser.add_argument("--allow-incomplete", action="store_true")
    main(parser.parse_args())
