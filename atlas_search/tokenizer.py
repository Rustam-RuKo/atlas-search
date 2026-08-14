"""Unicode-aware text normalization and tokenization."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Protocol


_WORD_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)


class Tokenizer:
    """Convert text into normalized string tokens.

    AtlasSearch intentionally keeps tokens as readable strings. Unknown words
    are therefore indexed automatically instead of being silently discarded by
    a fixed vocabulary file.
    """

    def __init__(self, stop_words: Iterable[str] | None = None) -> None:
        self.stop_words = {
            self.normalize(word) for word in (stop_words or ()) if word.strip()
        }

    @staticmethod
    def normalize(text: str) -> str:
        return unicodedata.normalize("NFKC", text).casefold().strip()

    def tokenize(self, text: str) -> list[str]:
        normalized = self.normalize(text)
        if not normalized:
            return []
        return [
            token
            for token in _WORD_PATTERN.findall(normalized)
            if token not in self.stop_words
        ]

    def unique_terms(self, text: str) -> tuple[str, ...]:
        """Return terms once each while preserving query order."""
        return tuple(dict.fromkeys(self.tokenize(text)))


class LanguageAnalyzer(Protocol):
    """Contract implemented by language-specific token analyzers."""

    def analyze(self, token: str) -> str:
        """Normalize one already case-folded token."""


class _SuffixAnalyzer:
    def __init__(self, stop_words: Iterable[str], suffixes: Iterable[str]) -> None:
        self.stop_words = set(stop_words)
        self.suffixes = tuple(sorted(suffixes, key=len, reverse=True))

    def analyze(self, token: str) -> str:
        if token in self.stop_words:
            return ""
        for suffix in self.suffixes:
            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                return token[: -len(suffix)]
        return token


class EnglishAnalyzer(_SuffixAnalyzer):
    def __init__(self) -> None:
        super().__init__(
            {"a", "an", "and", "are", "for", "in", "of", "on", "the", "to"},
            ("ingly", "edly", "ments", "ment", "ies", "ing", "ed", "es", "s"),
        )


class RussianAnalyzer(_SuffixAnalyzer):
    def __init__(self) -> None:
        super().__init__(
            {"а", "без", "в", "для", "и", "из", "на", "не", "по", "с"},
            (
                "иями", "ями", "ами", "ого", "ему", "ому", "ение", "ений",
                "ий", "ый", "ая", "ое", "ые", "ов", "ев", "ам", "ям", "ах",
                "ях", "ой", "ей", "ы", "и", "а", "я",
            ),
        )


class UzbekAnalyzer(_SuffixAnalyzer):
    def __init__(self) -> None:
        super().__init__(
            {"bir", "bu", "ham", "uchun", "va", "yoki"},
            (
                "laringiz", "larimiz", "ning", "lardan", "larga", "lari", "lar",
                "dan", "ga", "ka", "da", "ta", "ni",
            ),
        )

    def analyze(self, token: str) -> str:
        # Treat the common ASCII and typographic apostrophe spellings identically.
        return super().analyze(
            token.replace("ʻ", "'").replace("‘", "'").replace("’", "'").replace("`", "'")
        )


class MultilingualTokenizer(Tokenizer):
    """Analyze English, Russian and Uzbek text with deterministic light stemming.

    Language selection is automatic per token. Callers may force a language for
    ambiguous Latin-script text with ``default_language``.
    """

    def __init__(self, default_language: str = "english") -> None:
        super().__init__()
        self.default_language = default_language
        self.analyzers: dict[str, LanguageAnalyzer] = {
            "english": EnglishAnalyzer(),
            "russian": RussianAnalyzer(),
            "uzbek": UzbekAnalyzer(),
        }
        if default_language not in self.analyzers:
            raise ValueError("default_language must be english, russian, or uzbek")

    @staticmethod
    def detect_language(token: str, default: str = "english") -> str:
        if any("\u0400" <= character <= "\u04ff" for character in token):
            return "russian"
        if any(character in token for character in ("o'", "g'", "oʻ", "gʻ", "o’", "g’")):
            return "uzbek"
        return default

    @staticmethod
    def _raw_tokens(text: str) -> list[str]:
        normalized = (
            Tokenizer.normalize(text)
            .replace("ʻ", "'")
            .replace("‘", "'")
            .replace("’", "'")
            .replace("`", "'")
        )
        if not normalized:
            return []
        # Preserve apostrophes inside Uzbek words while discarding punctuation.
        return re.findall(r"[^\W_]+(?:'[^\W_]+)?", normalized, flags=re.UNICODE)

    def tokenize_for_language(self, text: str, language: str) -> list[str]:
        language_key = self.normalize(language)
        aliases = {
            "en": "english", "english": "english",
            "ru": "russian", "русский": "russian", "russian": "russian",
            "uz": "uzbek", "o'zbek": "uzbek", "uzbek": "uzbek",
        }
        analyzer_name = aliases.get(language_key)
        if analyzer_name is None:
            raise ValueError(f"unsupported analyzer language: {language}")
        analyzer = self.analyzers[analyzer_name]
        return [value for token in self._raw_tokens(text) if (value := analyzer.analyze(token))]

    def tokenize(self, text: str) -> list[str]:
        analyzed: list[str] = []
        for token in self._raw_tokens(text):
            language = self.detect_language(token, self.default_language)
            value = self.analyzers[language].analyze(token)
            if value:
                analyzed.append(value)
        return analyzed
