"""AtlasSearch: a small, explainable information-retrieval engine."""

from .engine import SearchEngine
from .models import Document, SearchFilters, SearchResult
from .tokenizer import MultilingualTokenizer, Tokenizer

__all__ = [
    "Document",
    "MultilingualTokenizer",
    "SearchEngine",
    "SearchFilters",
    "SearchResult",
    "Tokenizer",
]

__version__ = "2.0.0"
