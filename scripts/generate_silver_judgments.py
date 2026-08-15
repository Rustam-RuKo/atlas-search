"""Generate title-based silver qrels for pipeline checks, never human claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlas_search.tokenizer import MultilingualTokenizer


def generate(corpus: Path, queries_path: Path, output: Path) -> None:
    tokenizer = MultilingualTokenizer()
    documents = []
    with corpus.open("r", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            title = str(item["program"])
            documents.append(
                (int(item["id"]), tokenizer.normalize(title), set(tokenizer.tokenize(title)))
            )
    queries = [
        line.strip()
        for line in queries_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    payload = {}
    for query in queries:
        normalized = tokenizer.normalize(query)
        terms = set(tokenizer.tokenize(query))
        graded = []
        for document_id, title, title_terms in documents:
            overlap = len(terms & title_terms)
            if normalized in title:
                grade = 3
            elif terms and terms <= title_terms:
                grade = 2
            elif overlap >= max(1, len(terms) // 2):
                grade = 1
            else:
                continue
            graded.append((grade, overlap, document_id))
        graded.sort(key=lambda item: (-item[0], -item[1], item[2]))
        payload[query] = {
            "assessor": "automatic-title-heuristic-not-human",
            "grades": {str(document_id): grade for grade, _, document_id in graded[:20]},
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote silver judgments for {len(payload)} queries to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=Path("data/judgments/queries.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/judgments/silver.json"))
    arguments = parser.parse_args()
    generate(arguments.corpus, arguments.queries, arguments.output)
