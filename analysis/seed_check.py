"""Repeat the original baseline on the local daily cache and compare it with Colab."""

from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank.daily import read_day
from avito_rank.experiment import combine_days
from avito_rank.listwise import prior, train_ranker
from avito_rank.metric import NDCG
from avito_rank.trials import PARAMS, TREES


def compare(cache, previous):
    rows = []
    for day in (2, 3, 4):
        train, x = combine_days(cache, range(day - 1))
        models = {}
        for seed in (73, 42, 137):
            print("Fitting", day, seed, flush=True)
            models[seed] = train_ranker(train, x, dict(PARAMS, seed=seed), TREES)
        del x, train
        for view in ("full", "sparse"):
            meta, x = read_day(cache, day, sparse=view == "sparse")
            metric = NDCG(meta)
            raw = [
                prior(x) + model.predict(x, raw_score=True, num_threads=2)
                for model in models.values()
            ]
            scores = {str(seed): metric.mean(score) for seed, score in zip(models, raw)}
            row = dict(day=day, view=view, **scores, mean_ranker=metric.mean(np.mean(raw, axis=0)))
            if previous.exists():
                result = pd.read_csv(previous)
                match = result.query("day == @day and model == 'base' and view == @view")
                row["colab_73"] = match.ndcg.item()
            rows.append(row)
            print(row, flush=True)
            del x, meta
    return pd.DataFrame(rows)


if __name__ == "__main__":
    report = compare(Path("runs/daily"), Path("reports/results/colab_v1_metrics.csv"))
    report.to_csv("reports/results/local_seeds.csv", index=False)
