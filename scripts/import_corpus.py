"""Bulk import a prepared JSONL corpus into authoritative PostgreSQL."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from atlas_search import Document
from atlas_search.storage import PostgreSQLDocumentStore


def import_corpus(
    path: Path, database_url: str, batch_size: int, description_chars: int
) -> None:
    store = PostgreSQLDocumentStore(database_url)
    store.initialize()
    imported = 0
    batch = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            item["description"] = item["description"][:description_chars]
            batch.append(Document.from_dict(item))
            if len(batch) >= batch_size:
                count, revision = store.bulk_upsert(batch)
                imported += count
                print(f"imported={imported:,} revision={revision}", flush=True)
                batch.clear()
    if batch:
        count, revision = store.bulk_upsert(batch)
        imported += count
        print(f"imported={imported:,} revision={revision}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--database-url",
        default=os.getenv("ATLAS_SEARCH_DATABASE_URL"),
        required=os.getenv("ATLAS_SEARCH_DATABASE_URL") is None,
    )
    parser.add_argument("--batch-size", type=int, default=1_000)
    parser.add_argument("--description-chars", type=int, default=600)
    arguments = parser.parse_args()
    import_corpus(
        arguments.path,
        arguments.database_url,
        arguments.batch_size,
        arguments.description_chars,
    )
