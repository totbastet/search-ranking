"""LightGBM with a search-level softmax and a pCTR offset."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .metric import NDCG, group_sizes


def prior(frame):
    prob = frame.pctr.to_numpy(dtype=float).clip(1e-5, 1 - 1e-5)
    return 0.5 * (np.log(prob) - np.log1p(-prob))


def softmax_objective(weights, sizes):
    """Differentiate the weighted softmax cross-entropy for each contiguous search."""
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    totals = np.add.reduceat(weights, starts).repeat(sizes)

    def objective(raw, dataset):
        shifted = raw - np.maximum.reduceat(raw, starts).repeat(sizes)
        probabilities = np.exp(shifted)
        probabilities /= np.add.reduceat(probabilities, starts).repeat(sizes)
        expected = totals * probabilities
        return expected - weights, (expected * (1 - probabilities)).clip(min=1e-8)

    return objective


def train_ranker(meta, features, params, rounds, threads=2, callbacks=None):
    sizes = group_sizes(meta.search_id)
    weights = NDCG(meta).normalized_targets()
    settings = {
        "objective": softmax_objective(weights, sizes),
        "metric": "None",
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": threads,
        "verbosity": -1,
        "max_bin": 127,
        "seed": 42,
        **params,
    }
    dataset = lgb.Dataset(features, label=meta.target, group=sizes, init_score=prior(features))
    return lgb.train(settings, dataset, num_boost_round=rounds, callbacks=callbacks)


def predict(model, features, rounds):
    return prior(features) + model.predict(features, num_iteration=rounds, raw_score=True)


def quality(meta, scores):
    """Compute observed NDCG and an oracle that can only reorder the top k."""
    metric = NDCG(meta)
    result = {"ndcg10": metric.mean(scores)}
    order = np.lexsort((meta.item_id.to_numpy(), -np.asarray(scores), meta.search_id.to_numpy()))
    ranked = meta.iloc[order]
    positions = ranked.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    clicked = ranked.target.to_numpy() > 0
    best = (
        pd.Series(positions[clicked])
        .groupby(ranked.search_id.to_numpy()[clicked], sort=False)
        .min()
    )
    result["top1_action"] = best.eq(1).mean()
    result["top10_misses"] = int(best.gt(10).sum())
    result["active_searches"] = len(best)
    for k in (10, 20, 30):
        oracle = np.full(len(meta), -1.0)
        inside = order[positions <= k]
        oracle[inside] = meta.target.to_numpy()[inside]
        result[f"oracle_{k}"] = metric.mean(oracle)
    return result
