"""Checks for metric details and temporal leakage."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank.features import history_features, peer_features
from avito_rank.metric import NDCG
from avito_rank.related import related_features
from avito_rank.stress import partition_searches

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pack_submission


class MetricTests(unittest.TestCase):
    def test_linear_gain_string_tie_and_no_action(self):
        frame = pd.DataFrame(
            {
                "search_id": ["b", "a", "a", "a"],
                "item_id": ["0", "2", "10", "3"],
                "target": [0, 3, 1, 0],
            }
        )
        metric = NDCG(frame)
        discount = 1 / np.log2(3)
        expected = (1 + 3 * discount) / (3 + discount)
        self.assertAlmostEqual(metric.mean(np.zeros(len(frame))), expected)
        self.assertAlmostEqual(metric.mean(frame.target), 1)
        self.assertTrue(np.isnan(metric.per_search(frame.target)[1]))

    def test_matching_reference_for_random_groups(self):
        rng = np.random.default_rng(42)
        sizes = [3, 11, 26, 2, 5]
        frame = pd.DataFrame(
            [
                (str(group), str(item), rng.choice([0, 1, 3]), rng.integers(4))
                for group, size in enumerate(sizes)
                for item in range(size)
            ],
            columns=["search_id", "item_id", "target", "score"],
        ).sample(frac=1, random_state=42)
        expected = []
        for _, candidates in frame.groupby("search_id"):

            def dcg(values):
                return sum(value / np.log2(rank + 2) for rank, value in enumerate(values[:10]))

            ranked = candidates.sort_values(["score", "item_id"], ascending=[False, True])
            ideal = dcg(sorted(candidates.target, reverse=True))
            if ideal:
                expected.append(dcg(ranked.target.tolist()) / ideal)
        self.assertAlmostEqual(NDCG(frame).mean(frame.score), np.mean(expected))

    def test_official_packer_rejects_missing_pairs(self):
        keys = pd.DataFrame({"search_id": ["a", "a"], "item_id": ["10", "2"]})
        with self.assertRaises(ValueError):
            pack_submission.align_predictions(keys, keys.iloc[:1].assign(score=1.0))


class TemporalFeatureTests(unittest.TestCase):
    def test_density_partition_preserves_every_search_and_ignores_labels(self):
        rows = pd.DataFrame(
            {
                "search_id": np.repeat(np.arange(60), 3),
                "item_id": np.arange(180) % 49,
                "target": np.arange(180) % 2,
            }
        )
        pools = partition_searches(rows, 0.35, seed=17)
        np.testing.assert_array_equal(
            pools, partition_searches(rows.drop(columns="target"), 0.35, 17)
        )
        self.assertTrue(pd.Series(pools).groupby(rows.search_id).nunique().eq(1).all())
        self.assertGreater(len(np.unique(pools)), 1)

    def test_history_excludes_future_and_freezes_validation(self):
        train = pd.DataFrame(
            {
                "day": [0, 1, 2, 3],
                "target": [0, 1, 3, 1],
                "item_id": ["x"] * 4,
                "query": ["сумка"] * 4,
                "category": ["c"] * 4,
                "location_id": ["m"] * 4,
            }
        )
        valid = train.iloc[-2:].drop(columns="target").assign(day=[4, 5])
        fit, apply = history_features(train, valid, 2, 40)
        np.testing.assert_allclose(fit.item_history_views, np.log1p([0, 0, 1, 2]))
        np.testing.assert_allclose(apply.item_history_views, np.log1p([3, 3]))
        changed = train.assign(target=[0, 1, 3, 0])
        np.testing.assert_allclose(
            history_features(changed, valid, 2, 40)[1], apply, equal_nan=True
        )

    def test_pctr_peers_only_same_day_and_leave_self_out(self):
        rows = pd.DataFrame(
            {
                "day": [0, 0, 1],
                "search_id": ["a", "b", "c"],
                "item_id": ["x"] * 3,
                "query": ["сумка"] * 3,
                "pctr": [0.2, 0.4, 0.9],
            }
        )
        features = peer_features(rows)
        np.testing.assert_allclose(features.item_day_other_pctr_count, np.log1p([1, 1, 0]))
        np.testing.assert_allclose(
            features.item_day_other_pctr_gap, [-np.log(2), np.log(2), np.nan]
        )

    def test_related_search_estimates_shift_from_other_items(self):
        rows = pd.DataFrame(
            {
                "day": [1] * 6,
                "search_id": ["a"] * 3 + ["b"] * 3,
                "item_id": list("xyz") * 2,
                "query": ["cup"] * 6,
                "pctr": [0.4, 0.2, 0.4, 0.1, 0.1, 0.2],
            }
        )
        residual = related_features(rows).related_peer_residual
        self.assertAlmostEqual(residual.iloc[0], np.log(2))
        self.assertAlmostEqual(residual.iloc[3], -np.log(2))


if __name__ == "__main__":
    unittest.main()
