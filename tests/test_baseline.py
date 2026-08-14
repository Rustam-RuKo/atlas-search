import unittest

from atlas_search import Document
from atlas_search.baseline import linear_search


class BaselineTests(unittest.TestCase):
    def test_title_match_ranks_first(self) -> None:
        documents = [
            Document(1, "A", "Computer Science", "Algorithms", "X", "English", "Bachelor"),
            Document(2, "B", "Analytics", "Computer science", "X", "English", "Bachelor"),
        ]
        self.assertEqual(linear_search(documents, "computer science")[0][0].id, 1)


if __name__ == "__main__":
    unittest.main()

