import unittest

from atlas_search.index import InvertedIndex
from atlas_search.models import Document
from atlas_search.tokenizer import Tokenizer


def document(document_id: int, program: str, description: str = "") -> Document:
    return Document(
        id=document_id,
        university="Test University",
        program=program,
        description=description,
        city="Tashkent",
        language="English",
        degree="Bachelor",
    )


class InvertedIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = InvertedIndex(Tokenizer())

    def test_records_term_frequency(self) -> None:
        self.index.add_document(document(1, "Computer Science", "computer systems computer"))
        self.assertEqual(self.index.get_postings("description", "computer"), {1: 2})

    def test_replacing_document_does_not_accumulate_old_terms(self) -> None:
        self.index.add_document(document(1, "Computer Science"))
        self.index.add_document(document(1, "Molecular Biology"))
        self.assertEqual(self.index.get_postings("program", "computer"), {})
        self.assertEqual(self.index.get_postings("program", "molecular"), {1: 1})

    def test_remove_document_updates_index(self) -> None:
        self.index.add_document(document(1, "Computer Science"))
        self.assertTrue(self.index.remove_document(1))
        self.assertFalse(self.index.remove_document(1))
        self.assertEqual(self.index.documents, {})

    def test_match_all_requires_every_term(self) -> None:
        self.index.rebuild(
            [
                document(1, "Computer Science"),
                document(2, "Computer Engineering"),
            ]
        )
        self.assertEqual(
            self.index.candidate_documents(["computer", "science"], match_all=True),
            {1},
        )


if __name__ == "__main__":
    unittest.main()

