"""Trie-based autocomplete for program and university names."""

from __future__ import annotations

from dataclasses import dataclass, field

from .tokenizer import Tokenizer


@dataclass(slots=True)
class _TrieNode:
    children: dict[str, "_TrieNode"] = field(default_factory=dict)
    phrases: dict[str, int] = field(default_factory=dict)


class AutocompleteTrie:
    """Prefix tree that ranks suggestions by frequency and then alphabetically."""

    def __init__(self) -> None:
        self._root = _TrieNode()

    def clear(self) -> None:
        self._root = _TrieNode()

    def insert(self, phrase: str, popularity: int = 1) -> None:
        normalized = Tokenizer.normalize(phrase)
        if not normalized:
            return

        node = self._root
        for character in normalized:
            node = node.children.setdefault(character, _TrieNode())
            node.phrases[phrase] = node.phrases.get(phrase, 0) + popularity

    def suggest(self, prefix: str, limit: int = 5) -> list[str]:
        if limit <= 0:
            return []
        normalized = Tokenizer.normalize(prefix)
        if not normalized:
            return []

        node = self._root
        for character in normalized:
            node = node.children.get(character)
            if node is None:
                return []

        ranked = sorted(
            node.phrases.items(),
            key=lambda item: (-item[1], item[0].casefold(), item[0]),
        )
        return [phrase for phrase, _ in ranked[:limit]]

