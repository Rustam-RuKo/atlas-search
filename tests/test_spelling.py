import unittest

from atlas_search.spelling import BKTree, SpellingCorrector, levenshtein_distance


class SpellingTests(unittest.TestCase):
    def test_levenshtein_distance(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(levenshtein_distance("computer", "computre"), 2)

    def test_prefers_more_frequent_candidate_on_distance_tie(self) -> None:
        corrector = SpellingCorrector({"cat": 2, "cut": 10})
        self.assertEqual(corrector.suggest_word("cot", max_distance=1), "cut")

    def test_bk_tree_returns_only_terms_inside_distance(self) -> None:
        tree = BKTree(["book", "books", "cake", "boo"])
        self.assertEqual(
            sorted(tree.search("bok", max_distance=1)),
            [(1, "boo"), (1, "book")],
        )


if __name__ == "__main__":
    unittest.main()
