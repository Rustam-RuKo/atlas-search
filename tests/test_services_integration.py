import os
import unittest

from atlas_search import Document
from atlas_search.cache import RedisSearchCache
from atlas_search.models import SearchResult
from atlas_search.storage import PostgreSQLDocumentStore


@unittest.skipUnless(os.getenv("ATLAS_TEST_DATABASE_URL"), "integration services not configured")
class ServiceIntegrationTests(unittest.TestCase):
    def test_postgres_authoritative_round_trip(self) -> None:
        store = PostgreSQLDocumentStore(os.environ["ATLAS_TEST_DATABASE_URL"])
        store.initialize()
        source = Document(
            987_654_321,
            "Integration University",
            "Distributed Search",
            "Shards and replicas",
            "Global",
            "English",
            "Reference",
        )
        revision = store.upsert(source)
        self.assertIn(source, store.load())
        removed, next_revision = store.delete(source.id)
        self.assertTrue(removed)
        self.assertGreater(next_revision, revision)

    def test_redis_cache_round_trip(self) -> None:
        import redis

        client = redis.Redis.from_url(os.environ["ATLAS_TEST_REDIS_URL"], decode_responses=True)
        cache = RedisSearchCache(client, minimum_hits=1, namespace="atlas:test")
        document = Document(1, "U", "P", "D", "C", "English", "Reference")
        expected = [SearchResult(document, 1.0, ("p",))]
        parameters = {"query": "p", "test": os.getpid()}
        cache.record(1, parameters, expected)
        self.assertEqual(cache.get(1, parameters), expected)


if __name__ == "__main__":
    unittest.main()
