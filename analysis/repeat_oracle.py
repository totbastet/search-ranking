"""Upper bounds when only repeated items can move freely in each result list."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank.daily import read_day
from avito_rank.experiment import combine_days
from avito_rank.listwise import predict, train_ranker
from avito_rank.metric import DISCOUNTS, NDCG


def best_merge(fixed, movable):
    """Max DCG@10 preserving order within fixed, allowing any order in movable."""
    # For any chosen slots, descending gain is optimal for the movable items.
    movable = sorted(movable, reverse=True)[:10]
    fixed = fixed[:10]
    scores = {0: 0.0}
    for pos, discount in enumerate(DISCOUNTS[: len(fixed) + len(movable)]):
        new = {}
        for used, score in scores.items():
            if used < len(movable):
                new[used + 1] = max(new.get(used + 1, -1), score + movable[used] * discount)
            if pos - used < len(fixed):
                new[used] = max(new.get(used, -1), score + fixed[pos - used] * discount)
        scores = new
    return max(scores.values())


def evaluate(cache, model, trees, sparse):
    meta, features = read_day(cache, 4, sparse=sparse)
    scores = predict(model, features, trees)
    metric = NDCG(meta)
    assert metric.active.all()
    repeated = features.item_day_other_pctr_count.to_numpy() > 0
    order = np.lexsort((meta.item_id.to_numpy(), -scores, meta.search_id.to_numpy()))
    gains = meta.target.to_numpy()[order]
    repeats = repeated[order]
    bounds = []
    start = 0
    for size, ideal in zip(metric.sizes, metric.ideal):
        stop = start + size
        y = gains[start:stop]
        movable = repeats[start:stop]
        bounds.append(best_merge(y[~movable], y[movable]) / ideal)
        start = stop
    base = metric.per_search(scores)
    assert (np.array(bounds) >= base - 1e-10).all() and max(bounds) <= 1 + 1e-10
    return dict(
        view="sparse" if sparse else "full",
        searches=len(base),
        ndcg10=base.mean(),
        repeated_row_share_active=repeated.mean(),
        repeated_gain_share=gains[repeats].sum() / gains.sum(),
        repeat_only_oracle=np.mean(bounds),
        improvable_searches=int((bounds > base + 1e-9).sum()),
    )


def main():
    cache = Path("runs/daily")
    selection = json.loads(Path("reports/results/listwise.json").read_text())
    params = selection["config"]["models"][selection["model"]]
    trees = selection["trees"]
    train, features = combine_days(cache, [0, 1, 2])
    model = train_ranker(train, features, params, trees)
    results = pd.DataFrame([evaluate(cache, model, trees, sparse) for sparse in (False, True)])
    print(results.to_string(index=False))
    results.to_csv("reports/results/repeat_oracle.csv", index=False)


if __name__ == "__main__":
    main()
