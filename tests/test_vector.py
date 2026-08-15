import unittest

from atlas_search import Document
from atlas_search.tokenizer import MultilingualTokenizer
from atlas_search.vector import SemanticHasher, VectorIndex


def document(document_id: int, title: str, description: str) -> Document:
    return Document(
        document_id,
        "Wikipedia",
        title,
        description,
        "Global",
        "English",
        "Reference",
    )


class VectorIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = VectorIndex(SemanticHasher(MultilingualTokenizer()))
        self.index.rebuild(
            [
                document(1, "Computer science", "Algorithms and software"),
                document(2, "Molecular biology", "Genetics and cells"),
            ]
        )

    def test_retrieves_cross_language_concept(self) -> None:
        results = self.index.search("компьютер наука")
        self.assertEqual(next(iter(results)), 1)

    def test_incremental_replacement_removes_old_vector(self) -> None:
        self.index.add_document(document(1, "Fine art", "Painting and sculpture"))
        self.assertNotIn(1, self.index.search("computer software"))


if __name__ == "__main__":
    unittest.main()
