import unittest

from atlas_search.metrics import ndcg_at_k, precision_at_k, reciprocal_rank


class MetricTests(unittest.TestCase):
    def test_precision_at_k(self) -> None:
        self.assertEqual(precision_at_k([1, 2, 3], {1, 3}, 3), 2 / 3)

    def test_reciprocal_rank(self) -> None:
        self.assertEqual(reciprocal_rank([4, 3, 2], {3}), 0.5)

    def test_perfect_ndcg_is_one(self) -> None:
        self.assertAlmostEqual(ndcg_at_k([1, 2], {1: 3, 2: 1}, 2), 1.0)


if __name__ == "__main__":
    unittest.main()

