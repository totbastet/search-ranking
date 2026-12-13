"""Check grouping, raw-score gradients and the top-k oracle."""

import unittest

import numpy as np
import pandas as pd

from avito_rank.context import exposure_context, token_match
from avito_rank.listwise import quality, softmax_objective


class TestListwise(unittest.TestCase):
    def test_gradient_and_search_shift(self):
        weights = np.array([0, 1, 0, 0.3, 0.7])
        objective = softmax_objective(weights, np.array([2, 3]))
        scores = np.array([1.2, -0.4, 0.8, 1.3, -0.9])
        gradient, hessian = objective(scores, None)
        shifted, _ = objective(scores + np.array([75, 75, 300, 300, 300]), None)
        np.testing.assert_allclose(gradient, shifted)
        self.assertTrue((hessian > 0).all())

        def loss(pred):
            return sum(
                -sum(gain * np.log(np.exp(x) / np.exp(x).sum()))
                for gain, x in [(weights[:2], pred[:2]), (weights[2:], pred[2:])]
            )

        eps = np.eye(len(scores)) * 1e-6
        approx = [(loss(scores + d) - loss(scores - d)) / 2e-6 for d in eps]
        np.testing.assert_allclose(gradient, approx, atol=1e-6)

    def test_oracle_preserves_membership(self):
        meta = pd.DataFrame(
            {
                "item_id": [str(i) for i in range(11)],
                "search_id": ["a"] * 11,
                "target": [0] * 10 + [1],
            }
        )
        answer = quality(meta, -np.arange(len(meta)))
        self.assertEqual(answer["oracle_10"], 0)
        self.assertEqual(answer["oracle_20"], 1)

    def test_separate_letters_and_digits(self):
        self.assertEqual(token_match("s23", "s 23")[0], 1)
        self.assertEqual(token_match("s23", "s24")[0], 0)

    def test_nearest_appearance_is_by_age(self):
        rows = pd.DataFrame(
            {
                "item_id": ["x", "x", "x", "y"],
                "title": ["a"] * 4,
                "category": [1] * 4,
                "pctr": [0.1, 0.2, 0.3, 0.6],
                "search_id": ["a", "b", "c", "d"],
                "item_age_days": [1, 1.5, 1.25, 1],
            }
        )
        context = exposure_context(rows)
        np.testing.assert_allclose(context.closest_hours, [6, 6, 6, np.nan])


if __name__ == "__main__":
    unittest.main()
