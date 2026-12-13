"""Measure the sensitivity of a fixed ensemble to fewer same-day item repeats."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cli import blend
from .data import read_data
from .features import build_features, peer_features
from .metric import NDCG
from .models import baseline_scores, fit_model, model_features, predict_at
from .related import related_features
from .report import paired_interval


def partition_searches(frame, target, seed):
    """Keep each search intact. Calibrate pool sizes without reading the labels."""
    search_numbers, searches = pd.factorize(frame.search_id)
    keys = pd.factorize(frame.item_id)[0]
    random = np.random.default_rng(seed).random(len(searches))[search_numbers]
    best_error = np.inf
    # One large pool, other pools of equal size. Each search is scored exactly once.
    for count in (2, 3, 4, 5, 6, 8):
        for first_share in np.linspace(1 / count, 0.85, 12):
            bins = np.linspace(first_share, 1, count)
            pools = np.searchsorted(bins, random).astype(np.int32)
            key = keys * count + pools
            coverage = (np.bincount(key)[key] > 1).mean()
            if abs(coverage - target) < best_error:
                best_pools, best_error = pools, abs(coverage - target)
    return best_pools


def evaluate_density(data, selection, out, threads):
    train, test = read_data(data)
    test_coverage = test.duplicated(["day", "item_id"], keep=False).mean()
    del test
    day = selection["holdout_days"][0]
    fit = train.loc[train.day.le(day - 2)]
    valid = train.loc[train.day.eq(day)]
    del train
    specs = selection["config"]["experiments"]
    members = selection["members"]
    blocks = {block for name in members for block in specs[name]["blocks"]}
    train_features, features = build_features(fit, valid, blocks, lag=2, threads=threads)
    metric = NDCG(valid)
    baseline = metric.mean(baseline_scores(valid))
    models = {}
    for name in members:
        spec = specs[name]
        fit_x = model_features(train_features, spec["blocks"])
        models[name] = fit_model(spec, fit_x, fit, selection["iterations"][name], threads)
        del fit_x
    del fit, train_features

    def score(features):
        predictions = {}
        for name, model in models.items():
            spec = specs[name]
            matrix = model_features(features, spec["blocks"])
            predictions[name] = predict_at(
                model, spec["model"], matrix, selection["iterations"][name]
            )
        return metric.per_search(blend(valid, predictions, members))

    full = score(features)
    if not np.isclose(np.nanmean(full), selection["holdout_ndcg10"], atol=1e-7):
        raise ValueError("Control score changed. Confirm the input data and environment.")
    rows = []
    for seed in (17, 42, 73):
        pools = partition_searches(valid, test_coverage, seed)
        views = [part for _, part in valid.groupby(pools, sort=False)]
        for block, transform in (("peers", peer_features), ("related", related_features)):
            features[block] = pd.concat([transform(part) for part in views]).reindex(valid.index)
        sparse = score(features)
        delta = (sparse - full)[metric.active]
        low, high = paired_interval(delta)
        rows.append(
            {
                "day": day,
                "seed": seed,
                "searches": int(metric.active.sum()),
                "test_coverage": test_coverage,
                "full_coverage": valid.item_id.duplicated(keep=False).mean(),
                "pool_coverage": features["peers"].item_day_other_pctr_count.gt(0).mean(),
                "pctr": baseline,
                "full": np.nanmean(full),
                "sparse": np.nanmean(sparse),
                "delta": delta.mean(),
                "delta_lower": low,
                "delta_upper": high,
            }
        )
        print(rows[-1], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--selection", type=Path, default=Path("reports/results/selection.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/density.csv"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    evaluate_density(args.data, json.loads(args.selection.read_text()), args.out, args.threads)
