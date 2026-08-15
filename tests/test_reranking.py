import unittest

from atlas_search.reranking import LinearReranker, RankingFeatures


class RerankerTests(unittest.TestCase):
    def test_training_increases_relevant_example_margin(self) -> None:
        model = LinearReranker(weights=(0.0, 0.0, 0.0, 0.0))
        relevant = RankingFeatures(1.0, 1.0, 1.0, 1.0)
        irrelevant = RankingFeatures(0.0, 0.0, 0.0, 0.0)
        before = model.score(relevant) - model.score(irrelevant)
        model.fit([(relevant, 3.0), (irrelevant, 0.0)], epochs=30)
        after = model.score(relevant) - model.score(irrelevant)
        self.assertGreater(after, before)


if __name__ == "__main__":
    unittest.main()
