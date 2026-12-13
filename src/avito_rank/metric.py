"""Linear-gain, positive-search NDCG with the official tie break."""

import numpy as np
import pandas as pd

DISCOUNTS = 1 / np.log2(np.arange(2, 12))


def group_sizes(search_ids: pd.Series) -> np.ndarray:
    ids = search_ids.to_numpy()
    if not len(ids):
        raise ValueError("Ranking requires at least one candidate")
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    return np.diff(np.r_[starts, len(ids)]).astype(np.int32)


class NDCG:
    """Candidates can arrive in any order. Internally ties follow item_id."""

    def __init__(self, frame: pd.DataFrame):
        by_key = np.lexsort((frame.item_id.to_numpy(), frame.search_id.to_numpy()))
        self.searches = frame.search_id.iloc[by_key].drop_duplicates().to_numpy()
        self.sizes = group_sizes(frame.search_id.iloc[by_key])
        self.groups = np.repeat(np.arange(len(self.sizes)), self.sizes)
        targets = frame.target.to_numpy()[by_key].astype(np.float64)
        self.targets = targets
        self.by_key = by_key

        starts = np.repeat(np.cumsum(self.sizes) - self.sizes, self.sizes)
        ranks = np.arange(len(frame)) - starts
        self.top = ranks < len(DISCOUNTS)
        self.weights = DISCOUNTS[ranks[self.top]]
        self.top_groups = self.groups[self.top]
        self.ideal = self._dcg(np.lexsort((-targets, self.groups)))
        self.active = self.ideal > 0

    def _dcg(self, order: np.ndarray) -> np.ndarray:
        return np.bincount(
            self.top_groups,
            weights=self.targets[order[self.top]] * self.weights,
            minlength=len(self.sizes),
        )

    def per_search(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != self.targets.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite score per candidate")
        order = np.lexsort((-scores[self.by_key], self.groups))
        gain = self._dcg(order)
        return np.divide(gain, self.ideal, out=np.full_like(gain, np.nan), where=self.active)

    def mean(self, scores: np.ndarray) -> float:
        if not self.active.any():
            raise ValueError("NDCG is undefined without an action")
        return float(np.nanmean(self.per_search(scores)))

    def normalized_targets(self) -> np.ndarray:
        """Expected normalized gain is a pointwise surrogate for NDCG."""
        ideal = self.ideal[self.groups]
        values = np.divide(self.targets, ideal, out=np.zeros_like(ideal), where=ideal > 0)
        result = np.empty_like(values)
        result[self.by_key] = values
        return result
