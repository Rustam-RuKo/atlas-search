import unittest

from atlas_search.security import APIKeyAuthenticator, RedisRateLimiter


class FakeRedis:
    def __init__(self) -> None:
        self.values = {}

    def incr(self, key):
        self.values[key] = self.values.get(key, 0) + 1
        return self.values[key]

    def expire(self, key, seconds):
        return True


class SecurityTests(unittest.TestCase):
    def test_api_key_authentication(self) -> None:
        auth = APIKeyAuthenticator(["secret"])
        self.assertTrue(auth.authenticate("secret"))
        self.assertFalse(auth.authenticate("wrong"))
        self.assertFalse(auth.authenticate(None))

    def test_rate_limit_is_scoped_to_window(self) -> None:
        limiter = RedisRateLimiter(FakeRedis(), requests=2, window_seconds=60)
        self.assertTrue(limiter.allow("client", now=1)[0])
        self.assertTrue(limiter.allow("client", now=2)[0])
        self.assertFalse(limiter.allow("client", now=3)[0])
        self.assertTrue(limiter.allow("client", now=61)[0])


if __name__ == "__main__":
    unittest.main()
