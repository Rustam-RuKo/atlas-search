"""Domain models shared by the search engine and API."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Document:
    """A university program that can be indexed and searched."""

    id: int
    university: str
    program: str
    description: str
    city: str
    language: str
    degree: str
    tuition_usd: int | None = None
    scholarship_available: bool = False
    university_type: str = "Unknown"

    def searchable_fields(self) -> dict[str, str]:
        """Return text fields indexed by AtlasSearch."""
        return {
            "program": self.program,
            "university": self.university,
            "description": self.description,
            "city": self.city,
            "language": self.language,
            "degree": self.degree,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Document:
        return cls(
            id=int(value["id"]),
            university=str(value["university"]),
            program=str(value["program"]),
            description=str(value.get("description", "")),
            city=str(value.get("city", "")),
            language=str(value.get("language", "")),
            degree=str(value.get("degree", "")),
            tuition_usd=(
                int(value["tuition_usd"])
                if value.get("tuition_usd") is not None
                else None
            ),
            scholarship_available=bool(value.get("scholarship_available", False)),
            university_type=str(value.get("university_type", "Unknown")),
        )


@dataclass(frozen=True, slots=True)
class SearchFilters:
    """Optional structured constraints applied before final ranking."""

    city: str | None = None
    language: str | None = None
    degree: str | None = None
    max_tuition_usd: int | None = None
    scholarship_available: bool | None = None
    university_type: str | None = None

    @staticmethod
    def _same(left: str, right: str) -> bool:
        return left.casefold().strip() == right.casefold().strip()

    def matches(self, document: Document) -> bool:
        if self.city and not self._same(document.city, self.city):
            return False
        if self.language and not self._same(document.language, self.language):
            return False
        if self.degree and not self._same(document.degree, self.degree):
            return False
        if self.university_type and not self._same(
            document.university_type, self.university_type
        ):
            return False
        if self.max_tuition_usd is not None:
            if document.tuition_usd is None:
                return False
            if document.tuition_usd > self.max_tuition_usd:
                return False
        return not (
            self.scholarship_available is not None
            and document.scholarship_available != self.scholarship_available
        )


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One ranked search result with explainability information."""

    document: Document
    score: float
    matched_terms: tuple[str, ...]
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rerank_score: float = 0.0
