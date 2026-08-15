"""Initialize PostgreSQL and import demo data exactly once."""

import os
from pathlib import Path

from .storage import JSONDocumentStore, PostgreSQLDocumentStore


def main() -> None:
    database_url = os.environ["ATLAS_SEARCH_DATABASE_URL"]
    data_path = Path(os.getenv("ATLAS_SEARCH_DATA", "/app/data/documents.json"))
    store = PostgreSQLDocumentStore(database_url)
    store.initialize()
    imported = store.seed_if_empty(JSONDocumentStore(data_path).load())
    print(f"database initialized; imported={imported}; revision={store.revision()}")


if __name__ == "__main__":
    main()
