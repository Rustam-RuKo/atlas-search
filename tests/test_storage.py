import tempfile
import unittest
from pathlib import Path

from atlas_search import Document
from atlas_search.storage import JSONDocumentStore


class StorageTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        source = Document(
            id=1,
            university="Test University",
            program="Computer Science",
            description="Algorithms",
            city="Tashkent",
            language="English",
            degree="Bachelor",
            tuition_usd=5_000,
            scholarship_available=True,
            university_type="Private",
        )
        with tempfile.TemporaryDirectory() as directory:
            store = JSONDocumentStore(Path(directory) / "documents.json")
            store.save([source])
            self.assertEqual(store.load(), [source])


if __name__ == "__main__":
    unittest.main()

