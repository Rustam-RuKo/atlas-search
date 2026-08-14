"""Run a small AtlasSearch demonstration from the command line."""

from pathlib import Path

from atlas_search import SearchEngine, SearchFilters
from atlas_search.storage import JSONDocumentStore


DATA_PATH = Path(__file__).parent / "data" / "documents.json"


def print_results(engine: SearchEngine, query: str, **search_options: object) -> None:
    print("\n" + "=" * 76)
    print(f'QUERY: "{query}"')
    print("=" * 76)
    results = engine.search(query, **search_options)
    if not results:
        print("No results.")
        suggestion = engine.suggest_query(query)
        if suggestion:
            print(f"Did you mean: {suggestion}?")
        return

    for rank, result in enumerate(results, start=1):
        document = result.document
        print(
            f"{rank}. {document.university} — {document.program}\n"
            f"   {document.city} | {document.language} | {document.degree}\n"
            f"   score={result.score:.4f} | matched={', '.join(result.matched_terms)}"
        )


def main() -> None:
    engine = SearchEngine()
    engine.rebuild(JSONDocumentStore(DATA_PATH).load())

    print(f"Indexed {engine.document_count} sample documents.")
    print("Autocomplete for 'comp':", engine.suggest("comp"))
    print("Spelling suggestion for 'computre scince':", engine.suggest_query("computre scince"))

    print_results(engine, "computer science")
    print_results(engine, "molecular biology bioinformatics")
    print_results(
        engine,
        "engineering",
        filters=SearchFilters(city="Shanghai", language="English"),
    )


if __name__ == "__main__":
    main()

