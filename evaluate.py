"""Evaluate the demo collection using explicit graded relevance judgments."""

import json
from pathlib import Path

from atlas_search import SearchEngine
from atlas_search.metrics import mean, ndcg_at_k, precision_at_k, reciprocal_rank
from atlas_search.storage import JSONDocumentStore


DATA_PATH = Path(__file__).parent / "data" / "documents.json"
JUDGMENTS_PATH = Path(__file__).parent / "data" / "relevance_judgments.json"


def load_judgments(path: Path = JUDGMENTS_PATH) -> dict[str, dict[int, float]]:
    """Load qrels; grades are 3=highly, 2=relevant, 1=partially relevant."""
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    return {
        query: {int(document_id): float(grade) for document_id, grade in grades.items()}
        for query, grades in payload.items()
    }


def main(k: int = 10) -> None:
    engine = SearchEngine()
    engine.rebuild(JSONDocumentStore(DATA_PATH).load())

    precisions: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []

    for query, judgments in load_judgments().items():
        ranked_ids = [
            result.document.id for result in engine.search(query, limit=k)
        ]
        relevant_ids = {document_id for document_id, grade in judgments.items() if grade > 0}
        precision = precision_at_k(ranked_ids, relevant_ids, k)
        rr = reciprocal_rank(ranked_ids, relevant_ids)
        ndcg = ndcg_at_k(ranked_ids, judgments, k)
        precisions.append(precision)
        reciprocal_ranks.append(rr)
        ndcgs.append(ndcg)
        print(
            f"{query:38} P@{k}={precision:.3f} "
            f"RR={rr:.3f} NDCG@{k}={ndcg:.3f}"
        )

    print("-" * 76)
    print(f"Mean Precision@{k}: {mean(precisions):.3f}")
    print(f"MRR:              {mean(reciprocal_ranks):.3f}")
    print(f"Mean NDCG@{k}:     {mean(ndcgs):.3f}")


if __name__ == "__main__":
    main()
