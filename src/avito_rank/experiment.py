"""Validate on two development days, freeze the choice, then score the last day."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .cli import write_json, write_submission
from .daily import read_day
from .data import KEYS
from .listwise import predict, quality, train_ranker
from .metric import NDCG
from .report import paired_interval


def combine_days(cache, days):
    chunks = [read_day(cache, day) for day in days]
    meta, matrices = zip(*chunks)
    return pd.concat(meta, ignore_index=True), pd.concat(matrices, ignore_index=True)


def evaluate(cache, config, out, threads):
    out.mkdir(exist_ok=False, parents=True)
    stages = config["checkpoints"]
    rows = []
    for day in (2, 3, 4):
        if day == 4:
            development = pd.DataFrame(rows)
            means = development.groupby(["model", "trees"])[["ndcg10", "sparse"]].mean()
            chosen = means.mean(axis=1).idxmax()
            selection = {"model": chosen[0], "trees": int(chosen[1]), "config": config}
            write_json(out / "selection.json", selection)
            print("Frozen on days 2 and 3", chosen, flush=True)
        train, features = combine_days(cache, range(day - 1))
        valid, full = read_day(cache, day)
        _, sparse = read_day(cache, day, sparse=True)
        metric = NDCG(valid)
        for name, params in config["models"].items():
            if day == 4 and name != chosen[0]:
                continue
            rounds = [int(chosen[1])] if day == 4 else stages
            model = train_ranker(train, features, params, max(rounds), threads)
            for trees in rounds:
                scores = predict(model, full, trees)
                sparse_scores = predict(model, sparse, trees)
                row = {
                    "day": day,
                    "model": name,
                    "trees": trees,
                    "ndcg10": metric.mean(scores),
                    "sparse": metric.mean(sparse_scores),
                }
                rows.append(row)
                print(row, flush=True)
        pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
        if day == 4:
            diagnostics = []
            for model_name, prediction in [
                ("pctr", full.pctr.to_numpy()),
                ("listwise", scores),
                ("sparse", sparse_scores),
            ]:
                diagnostics.append({"model": model_name, **quality(valid, prediction)})
            pd.DataFrame(diagnostics).to_csv(out / "oracle.csv", index=False)
            per_search = pd.DataFrame(
                {
                    "search_id": metric.searches,
                    "listwise": metric.per_search(scores),
                    "sparse": metric.per_search(sparse_scores),
                }
            )
            per_search.to_csv(out / "day4.csv", index=False)
            delta = per_search.listwise - metric.per_search(full.pctr.to_numpy())
            write_json(out / "uncertainty.json", {"vs_pctr": paired_interval(delta.to_numpy())})
        del train, features, valid, full, sparse, model


def submit(cache, data, selection, out, threads):
    out.mkdir(exist_ok=False, parents=True)
    train, features = combine_days(cache, range(5))
    params = selection["config"]["models"][selection["model"]]
    rounds = selection["trees"]
    model = train_ranker(train, features, params, rounds, threads)
    del train, features
    results = []
    for day in range(8, 13):
        meta, features = read_day(cache, day)
        results.append(meta[KEYS].assign(score=predict(model, features, rounds)))
    predictions = pd.concat(results, ignore_index=True)
    keys = pd.read_csv(data / "test.csv.gz", usecols=KEYS, dtype=str, keep_default_na=False)
    aligned = keys.merge(predictions, how="left", on=KEYS, validate="one_to_one")
    write_submission(
        data,
        out,
        keys,
        aligned.score,
        Path("pack_submission.py"),
        data / "packed_sample_submission.csv",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["evaluate", "submit"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("runs/daily"))
    parser.add_argument("--config", type=Path, default=Path("configs/listwise.json"))
    parser.add_argument("--selection", type=Path, default=Path("runs/listwise/selection.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate(args.cache, json.loads(args.config.read_text()), args.out, args.threads)
    else:
        submit(
            args.cache, args.data, json.loads(args.selection.read_text()), args.out, args.threads
        )
