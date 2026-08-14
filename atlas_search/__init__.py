"""AtlasSearch: a small, explainable information-retrieval engine."""

from .engine import SearchEngine
from .models import Document, SearchFilters, SearchResult
from .tokenizer import MultilingualTokenizer, Tokenizer

__all__ = [
    "Document",
    "SearchEngine",
    "SearchFilters",
    "SearchResult",
    "MultilingualTokenizer",
    "Tokenizer",
]

__version__ = "1.0.0"
