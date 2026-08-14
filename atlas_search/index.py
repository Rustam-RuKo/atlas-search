"""Field-aware inverted index."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from .models import Document
from .tokenizer import Tokenizer


class InvertedIndex:
    """Map field -> term -> document ID -> term frequency."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.documents: dict[int, Document] = {}
        self.postings: dict[str, dict[str, dict[int, int]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        self.document_lengths: dict[str, dict[int, int]] = defaultdict(dict)
        self.field_total_lengths: dict[str, int] = defaultdict(int)
        self._document_terms: dict[int, dict[str, set[str]]] = {}

    @property
    def fields(self) -> tuple[str, ...]:
        if self.documents:
            first = next(iter(self.documents.values()))
            return tuple(first.searchable_fields())
        return ("program", "university", "description", "city", "language", "degree")

    @property
    def vocabulary(self) -> set[str]:
        terms: set[str] = set()
        for field_postings in self.postings.values():
            terms.update(field_postings)
        return terms

    def clear(self) -> None:
        self.documents.clear()
        self.postings.clear()
        self.document_lengths.clear()
        self.field_total_lengths.clear()
        self._document_terms.clear()

    def add_document(self, document: Document) -> None:
        """Insert or safely replace a document."""
        if document.id in self.documents:
            self.remove_document(document.id)

        self.documents[document.id] = document
        document_terms: dict[str, set[str]] = {}

        for field, text in document.searchable_fields().items():
            tokens = self.tokenizer.tokenize(text)
            frequencies = Counter(tokens)
            document_terms[field] = set(frequencies)
            self.document_lengths[field][document.id] = len(tokens)
            self.field_total_lengths[field] += len(tokens)

            for term, frequency in frequencies.items():
                self.postings[field][term][document.id] = frequency

        self._document_terms[document.id] = document_terms

    def remove_document(self, document_id: int) -> bool:
        if document_id not in self.documents:
            return False

        for field, terms in self._document_terms[document_id].items():
            old_length = self.document_lengths[field].pop(document_id, 0)
            self.field_total_lengths[field] -= old_length

            for term in terms:
                term_postings = self.postings[field][term]
                term_postings.pop(document_id, None)
                if not term_postings:
                    del self.postings[field][term]

        del self._document_terms[document_id]
        del self.documents[document_id]
        return True

    def rebuild(self, documents: Iterable[Document]) -> None:
        self.clear()
        for document in documents:
            self.add_document(document)

    def get_postings(self, field: str, term: str) -> dict[int, int]:
        return self.postings.get(field, {}).get(term, {})

    def document_frequency(self, field: str, term: str) -> int:
        return len(self.get_postings(field, term))

    def average_document_length(self, field: str) -> float:
        count = len(self.document_lengths.get(field, {}))
        if count == 0:
            return 0.0
        return self.field_total_lengths[field] / count

    def candidate_documents(
        self, query_terms: Iterable[str], *, match_all: bool = False
    ) -> set[int]:
        """Find documents matching any or every query term across all fields."""
        term_sets: list[set[int]] = []

        for term in dict.fromkeys(query_terms):
            matches: set[int] = set()
            for field in self.fields:
                matches.update(self.get_postings(field, term))
            term_sets.append(matches)

        if not term_sets:
            return set()
        if match_all:
            return set.intersection(*term_sets)
        return set.union(*term_sets)

    def matched_terms(self, document_id: int, query_terms: Iterable[str]) -> tuple[str, ...]:
        matched: list[str] = []
        for term in dict.fromkeys(query_terms):
            if any(document_id in self.get_postings(field, term) for field in self.fields):
                matched.append(term)
        return tuple(matched)

    def aggregate_term_frequency(self, term: str) -> int:
        return sum(
            sum(self.get_postings(field, term).values()) for field in self.fields
        )

    def export_state(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serializable representation of the index."""
        return {
            "documents": [
                document.to_dict()
                for document in sorted(self.documents.values(), key=lambda item: item.id)
            ],
            "postings": {
                field: {
                    term: {str(doc_id): frequency for doc_id, frequency in sorted(values.items())}
                    for term, values in sorted(field_postings.items())
                }
                for field, field_postings in sorted(self.postings.items())
            },
            "document_lengths": {
                field: {str(doc_id): length for doc_id, length in sorted(values.items())}
                for field, values in sorted(self.document_lengths.items())
            },
            "field_total_lengths": dict(sorted(self.field_total_lengths.items())),
            "document_terms": {
                str(doc_id): {field: sorted(terms) for field, terms in sorted(fields.items())}
                for doc_id, fields in sorted(self._document_terms.items())
            },
        }

    def import_state(self, state: dict[str, Any]) -> None:
        """Replace this index from a validated snapshot payload."""
        documents = {
            document.id: document
            for document in (Document.from_dict(item) for item in state["documents"])
        }
        postings = defaultdict(lambda: defaultdict(dict))
        for field, field_postings in state["postings"].items():
            for term, values in field_postings.items():
                postings[field][term] = {int(doc_id): int(tf) for doc_id, tf in values.items()}
        document_lengths = defaultdict(dict)
        for field, values in state["document_lengths"].items():
            document_lengths[field] = {
                int(doc_id): int(length) for doc_id, length in values.items()
            }
        document_terms = {
            int(doc_id): {field: set(terms) for field, terms in fields.items()}
            for doc_id, fields in state["document_terms"].items()
        }

        self.documents = documents
        self.postings = postings
        self.document_lengths = document_lengths
        self.field_total_lengths = defaultdict(
            int, {field: int(value) for field, value in state["field_total_lengths"].items()}
        )
        self._document_terms = document_terms
