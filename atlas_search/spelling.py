"""Small, transparent spelling-correction component."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


def levenshtein_distance(left: str, right: str) -> int:
    """Return the minimum single-character edits required to change a word."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) < len(right):
        left, right = right, left

    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            insertion = current[right_index - 1] + 1
            deletion = previous[right_index] + 1
            replacement = previous[right_index - 1] + (
                left_character != right_character
            )
            current.append(min(insertion, deletion, replacement))
        previous = current
    return previous[-1]


@dataclass(slots=True)
class _BKNode:
    term: str
    children: dict[int, _BKNode] = field(default_factory=dict)


class BKTree:
    """Metric tree for sub-linear edit-distance candidate lookup."""

    def __init__(self, terms: list[str] | None = None) -> None:
        self.root: _BKNode | None = None
        for term in terms or []:
            self.add(term)

    def add(self, term: str) -> None:
        if self.root is None:
            self.root = _BKNode(term)
            return
        node = self.root
        while True:
            distance = levenshtein_distance(term, node.term)
            if distance == 0:
                return
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = _BKNode(term)
                return
            node = child

    def search(self, term: str, max_distance: int) -> list[tuple[int, str]]:
        if max_distance < 0:
            raise ValueError("max_distance cannot be negative")
        matches: list[tuple[int, str]] = []
        pending = [self.root] if self.root is not None else []
        while pending:
            node = pending.pop()
            distance = levenshtein_distance(term, node.term)
            if distance <= max_distance:
                matches.append((distance, node.term))
            lower, upper = distance - max_distance, distance + max_distance
            pending.extend(
                child for edge, child in node.children.items() if lower <= edge <= upper
            )
        return matches


class SpellingCorrector:
    """Choose the closest known term, preferring frequent terms on ties."""

    def __init__(
        self,
        term_frequencies: Mapping[str, int] | None = None,
        *,
        max_tree_terms: int = 50_000,
    ) -> None:
        if max_tree_terms < 1:
            raise ValueError("max_tree_terms must be positive")
        self.max_tree_terms = max_tree_terms
        self.term_frequencies = dict(term_frequencies or {})
        self.tree_terms: set[str] = set()
        self.tree = BKTree()
        self._rebuild_tree()

    def _rebuild_tree(self) -> None:
        ranked = sorted(
            self.term_frequencies,
            key=lambda term: (-self.term_frequencies[term], term),
        )[: self.max_tree_terms]
        self.tree_terms = set(ranked)
        self.tree = BKTree(ranked)

    def update(self, term_frequencies: Mapping[str, int]) -> None:
        self.term_frequencies = dict(term_frequencies)
        self._rebuild_tree()

    def add_terms(self, term_frequencies: Mapping[str, int]) -> None:
        for term, frequency in term_frequencies.items():
            if frequency <= 0:
                continue
            if term not in self.term_frequencies and len(self.tree_terms) < self.max_tree_terms:
                self.tree.add(term)
                self.tree_terms.add(term)
            self.term_frequencies[term] = self.term_frequencies.get(term, 0) + frequency

    def remove_terms(self, term_frequencies: Mapping[str, int]) -> None:
        for term, frequency in term_frequencies.items():
            remaining = self.term_frequencies.get(term, 0) - frequency
            if remaining > 0:
                self.term_frequencies[term] = remaining
            else:
                self.term_frequencies.pop(term, None)

    def suggest_word(self, word: str, max_distance: int = 2) -> str | None:
        if word in self.term_frequencies:
            return word

        candidates = [
            (distance, -frequency, candidate)
            for distance, candidate in self.tree.search(word, max_distance)
            if (frequency := self.term_frequencies.get(candidate, 0)) > 0
        ]

        if not candidates:
            return None
        return min(candidates)[2]

    def suggest_query(self, terms: list[str], max_distance: int = 2) -> str | None:
        corrected: list[str] = []
        changed = False
        for term in terms:
            suggestion = self.suggest_word(term, max_distance=max_distance)
            if suggestion is None:
                corrected.append(term)
            else:
                corrected.append(suggestion)
                changed = changed or suggestion != term
        return " ".join(corrected) if changed else None
