import json
import tempfile
import unittest
from pathlib import Path

from atlas_search import Document, SearchEngine
from atlas_search.snapshots import IndexSnapshotStore, InvalidSnapshotError


def document() -> Document:
    return Document(
        id=1,
        university="Test University",
        program="Computer Science",
        description="Algorithms and systems",
        city="Tashkent",
        language="English",
        degree="Bachelor",
    )


class SnapshotTests(unittest.TestCase):
    def test_round_trip_preserves_searchable_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            source = SearchEngine()
            source.rebuild([document()])
            metadata = IndexSnapshotStore(path).save(source, source_revision=7)

            restored = SearchEngine()
            loaded = IndexSnapshotStore(path).load(restored, expected_revision=7)
            self.assertEqual(loaded.checksum, metadata.checksum)
            self.assertEqual(restored.search("algorithms")[0].document.id, 1)

    def test_rejects_stale_revision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = IndexSnapshotStore(Path(directory) / "index.json")
            engine = SearchEngine()
            engine.rebuild([document()])
            store.save(engine, source_revision=1)
            with self.assertRaises(InvalidSnapshotError):
                store.load(SearchEngine(), expected_revision=2)

    def test_rejects_checksum_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            store = IndexSnapshotStore(path)
            engine = SearchEngine()
            engine.rebuild([document()])
            store.save(engine, source_revision=1)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["index"]["documents"][0]["program"] = "Tampered"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(InvalidSnapshotError):
                store.load(SearchEngine(), expected_revision=1)


if __name__ == "__main__":
    unittest.main()
