import unittest
from itertools import combinations, permutations

import numpy as np

from analysis.repeat_oracle import best_merge
from avito_rank.metric import DISCOUNTS


class TestConstrainedOracle(unittest.TestCase):
    def test_merge_matches_exhaustive_search(self):
        for fixed, free in [([0, 3, 1], [1, 0, 3]), ([0, 1, 3], []), ([], [0, 1, 3])]:
            gains = np.array(fixed + free)
            legal = (
                order
                for order in permutations(range(len(gains)))
                if [i for i in order if i < len(fixed)] == list(range(len(fixed)))
            )
            exact = max(gains[list(order)] @ DISCOUNTS[: len(gains)] for order in legal)
            self.assertAlmostEqual(best_merge(fixed, free), exact)

    def test_top_ten_cutoff(self):
        self.assertAlmostEqual(best_merge([0] * 10 + [3], [1]), 1.0)
        possible = []
        for i, j in combinations(range(13), 2):
            gains = np.ones(13)
            gains[i], gains[j] = 0, 3
            possible.append(gains[:10] @ DISCOUNTS)
        self.assertAlmostEqual(best_merge([0, 3], [1] * 11), max(possible))
