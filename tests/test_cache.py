import unittest

from atlas_search.cache import RedisSearchCache
from atlas_search.models import Document, SearchResult


class FakeRedis:
    def __init__(self) -> None:
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def incr(self, key):
        self.values[key] = int(self.values.get(key, 0)) + 1
        return self.values[key]

    def expire(self, key, seconds):
        return True

    def setex(self, key, seconds, value):
        self.values[key] = value


def result() -> SearchResult:
    document = Document(1, "University", "Program", "Description", "City", "English", "Bachelor")
    return SearchResult(document, 1.25, ("program",))


class RedisCacheTests(unittest.TestCase):
    def test_caches_only_after_frequency_threshold(self) -> None:
        cache = RedisSearchCache(FakeRedis(), minimum_hits=2)
        parameters = {"query": "program", "limit": 10}
        self.assertFalse(cache.record(3, parameters, [result()]))
        self.assertIsNone(cache.get(3, parameters))
        self.assertTrue(cache.record(3, parameters, [result()]))
        self.assertEqual(cache.get(3, parameters), [result()])

    def test_revision_changes_cache_identity(self) -> None:
        cache = RedisSearchCache(FakeRedis(), minimum_hits=1)
        parameters = {"query": "program"}
        cache.record(3, parameters, [result()])
        self.assertIsNotNone(cache.get(3, parameters))
        self.assertIsNone(cache.get(4, parameters))


if __name__ == "__main__":
    unittest.main()
