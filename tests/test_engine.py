import unittest

from atlas_search import Document, MultilingualTokenizer, SearchEngine, SearchFilters


def document(
    document_id: int,
    program: str,
    description: str,
    *,
    city: str = "Tashkent",
    language: str = "English",
    tuition: int = 5_000,
    scholarship: bool = False,
) -> Document:
    return Document(
        id=document_id,
        university=f"University {document_id}",
        program=program,
        description=description,
        city=city,
        language=language,
        degree="Bachelor",
        tuition_usd=tuition,
        scholarship_available=scholarship,
        university_type="Public",
    )


class SearchEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = SearchEngine()
        self.engine.rebuild(
            [
                document(1, "Computer Science", "Algorithms and systems"),
                document(2, "Data Analytics", "Computer science methods"),
                document(
                    3,
                    "Software Engineering",
                    "Programming and databases",
                    city="Suzhou",
                    tuition=8_000,
                    scholarship=True,
                ),
            ]
        )

    def test_program_title_receives_stronger_weight(self) -> None:
        results = self.engine.search("computer science")
        self.assertEqual(results[0].document.id, 1)

    def test_unknown_query_returns_empty_list(self) -> None:
        self.assertEqual(self.engine.search("quantum-neurosymbolic"), [])

    def test_filters_are_applied(self) -> None:
        results = self.engine.search(
            "engineering",
            filters=SearchFilters(city="Suzhou", scholarship_available=True),
        )
        self.assertEqual([result.document.id for result in results], [3])

    def test_ties_are_deterministic_by_document_id(self) -> None:
        engine = SearchEngine()
        engine.rebuild(
            [
                document(9, "Biology", "research"),
                document(4, "Biology", "research"),
            ]
        )
        self.assertEqual(
            [result.document.id for result in engine.search("biology")],
            [4, 9],
        )

    def test_autocomplete(self) -> None:
        self.assertIn("Computer Science", self.engine.suggest("comp"))

    def test_spelling_suggestion(self) -> None:
        self.assertEqual(
            self.engine.suggest_query("computre scince"),
            "computer science",
        )

    def test_uses_configured_uzbek_analyzer_for_index_and_query(self) -> None:
        engine = SearchEngine(tokenizer=MultilingualTokenizer(default_language="uzbek"))
        engine.rebuild(
            [
                document(
                    20,
                    "Dasturiy injiniring",
                    "talabalar uchun dasturlar",
                    language="Uzbek",
                )
            ]
        )
        results = engine.search(
            "dasturlardan",
            filters=SearchFilters(language="Uzbek"),
        )
        self.assertEqual([result.document.id for result in results], [20])

    def test_search_modes_expose_component_scores(self) -> None:
        bm25 = self.engine.search("computer science", mode="bm25")[0]
        vector = self.engine.search("computer science", mode="vector")[0]
        hybrid = self.engine.search("computer science", mode="hybrid")[0]
        self.assertGreater(bm25.bm25_score, 0)
        self.assertGreater(vector.vector_score, 0)
        self.assertGreater(hybrid.rerank_score, 0)

    def test_incremental_replacement_updates_helpers(self) -> None:
        self.engine.add_document(document(1, "Quantum Computing", "Qubits"))
        self.assertNotIn("Computer Science", self.engine.suggest("computer"))
        self.assertIn("Quantum Computing", self.engine.suggest("quantum"))
        self.assertIsNone(self.engine.suggest_query("algoritms"))


if __name__ == "__main__":
    unittest.main()
