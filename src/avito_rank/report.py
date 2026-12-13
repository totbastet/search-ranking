"""Describe the data and compare rankings on action-bearing searches."""

import numpy as np
import pandas as pd

from .data import NUMERIC
from .features import normalize
from .metric import NDCG


def dataset_profile(frame: pd.DataFrame) -> dict:
    groups = frame.groupby("search_id", sort=False)
    result = {
        "rows": len(frame),
        "searches": groups.ngroups,
        "items": int(frame.item_id.nunique()),
        "days": [int(d) for d in sorted(frame.day.unique())],
        "search_size_quantiles": groups.size().quantile([0, 0.25, 0.5, 0.75, 0.95, 1]).to_dict(),
        "missing_share": {
            **{name: float(frame[name].isna().mean()) for name in NUMERIC if name in frame},
            **{name: float(frame[name].eq("").mean()) for name in ["query", "title"]},
        },
    }
    if "target" in frame:
        result["target_counts"] = frame.target.value_counts().sort_index().to_dict()
        result["searches_with_action"] = int(groups.target.max().gt(0).sum())
        result["searches_with_contact"] = int(groups.target.max().eq(3).sum())
    return result


def slices(frame, baseline, selected, fit_items):
    metric = NDCG(frame)
    by_search = pd.DataFrame(
        {
            "search_id": metric.searches,
            "candidates": metric.sizes,
            "pctr": metric.per_search(baseline),
            "selected": metric.per_search(selected),
        }
    ).set_index("search_id")
    meta = frame.groupby("search_id", sort=False).agg(
        day=("day", "first"), max_target=("target", "max")
    )
    action_rows = frame.loc[frame.target.gt(0), ["search_id", "item_id", "query", "title"]]
    shared_word = [
        bool(set(normalize(query).split()) & set(normalize(title).split()))
        for query, title in zip(action_rows["query"], action_rows.title)
    ]
    action_rows = action_rows.assign(
        shared_word=shared_word, known_item=action_rows.item_id.isin(fit_items)
    )
    action_meta = action_rows.groupby("search_id", sort=False).agg(
        any_shared_word=("shared_word", "any"), any_seen_item=("known_item", "any")
    )
    by_search = by_search.join(meta).join(action_meta).dropna(subset=["selected"])
    by_search["delta"] = by_search.selected - by_search.pctr

    masks = {
        "all": np.ones(len(by_search), dtype=bool),
        "has_contact": by_search.max_target.eq(3),
        "opens_only": by_search.max_target.eq(1),
        "at_most_10_candidates": by_search.candidates.le(10),
        "over_10_candidates": by_search.candidates.gt(10),
        "no_exact_word_in_any_action": by_search.any_shared_word.eq(False),
        "all_action_items_new": by_search.any_seen_item.eq(False),
        **{f"day_{day}": by_search.day.eq(day) for day in by_search.day.unique()},
    }
    rows = []
    for name, mask in masks.items():
        chunk = by_search.loc[mask]
        if len(chunk):
            means = chunk[["pctr", "selected", "delta"]].mean().to_dict()
            rows.append({"slice": name, "searches": len(chunk), **means})
    return pd.DataFrame(rows), by_search.sort_values("delta")


def paired_interval(deltas: np.ndarray, seed=42, replicates=500):
    """Compare two models by resampling complete search groups."""
    rng = np.random.default_rng(seed)
    means = [rng.choice(deltas, size=len(deltas), replace=True).mean() for _ in range(replicates)]
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]
