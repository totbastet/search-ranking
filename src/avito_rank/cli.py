"""Run local experiments, choose a candidate and create a verified submission."""

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEYS, read_data, validation_windows
from .features import build_features
from .metric import NDCG
from .models import (
    baseline_scores,
    choose_rounds,
    fit_model,
    model_features,
    predict_at,
    rank_scores,
)
from .report import dataset_profile, paired_interval, slices


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not config["experiments"] or not config["checkpoints"]:
        raise ValueError("Configure at least one experiment and checkpoint")
    if config["checkpoints"] != sorted(set(config["checkpoints"])) or config["checkpoints"][0] < 1:
        raise ValueError("Checkpoints must be increasing positive integers")
    reserved = {"file_order", "pctr", "lexical"}
    for name, spec in config["experiments"].items():
        if name in reserved:
            raise ValueError(f"Experiment name {name} is reserved")
        if not spec["blocks"] or set(spec["blocks"]) - {
            "tabular",
            "lexical",
            "history",
            "peers",
            "related",
            "expected",
            "semantic",
        }:
            raise ValueError(f"Invalid feature blocks in {name}")
        if "semantic" in spec["blocks"] and "semantics" not in config:
            raise ValueError(f"Missing semantics configuration for {name}")
    return config


def write_json(path, values):
    path.write_text(
        json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def describe(train, test):
    common = [column for column in train if column in test]
    return {
        "train": dataset_profile(train),
        "test": dataset_profile(test),
        "overlap": {
            "seen_item_share_test_rows": float(test.item_id.isin(train.item_id).mean()),
            "seen_query_share_test_rows": float(test["query"].isin(train["query"]).mean()),
        },
        "train_only_columns": sorted(set(train.columns) - set(common)),
        "test_only_columns": sorted(set(test.columns) - set(common)),
    }


def semantic_data(config, train, test, threads):
    if not any("semantic" in spec["blocks"] for spec in config["experiments"].values()):
        return None
    from .semantics import prepare_semantics

    settings = config["semantics"]
    return prepare_semantics(
        train, test, settings["model"], settings["batch_size"], settings["device"], threads
    )


def blend(frame, scores, members):
    if len(members) == 1:
        return scores[next(iter(members))]
    return sum(weight * rank_scores(frame, scores[name]) for name, weight in members.items())


def choose_experiment(development):
    names = list(development[0][2])
    singleton_scores = {
        name: float(np.mean([metric.mean(scores[name]) for _, metric, scores in development]))
        for name in names
    }
    best = max(names, key=singleton_scores.get)
    best_members, best_mean = {best: 1.0}, singleton_scores[best]
    shortlist = sorted(
        (name for name in names if name != "file_order"), key=singleton_scores.get, reverse=True
    )[:4]
    for left, right in combinations(shortlist, 2):
        for weight in (0.25, 0.5, 0.75):
            members = {left: weight, right: 1 - weight}
            score = float(
                np.mean(
                    [
                        metric.mean(blend(frame, scores, members))
                        for frame, metric, scores in development
                    ]
                )
            )
            if score > best_mean:
                best_members, best_mean = members, score
    return best_members, best_mean


def fold_predictions(config, fit, valid, semantic, threads, fixed_rounds=None):
    experiments = config["experiments"]
    blocks = {name for spec in experiments.values() for name in spec["blocks"]} | {"lexical"}
    start = time.monotonic()
    fit_blocks, valid_blocks = build_features(fit, valid, blocks, config["history_lag"], threads)
    print(f"  features: {time.monotonic() - start:.0f}s", flush=True)
    if semantic is not None:
        fit_blocks["semantic"] = semantic.loc[fit.index]
        valid_blocks["semantic"] = semantic.loc[valid.index]
    valid_scores = {
        "file_order": np.zeros(len(valid)),
        "pctr": baseline_scores(valid),
        "lexical": valid_blocks["lexical"]["idf_recall"].to_numpy(dtype=float),
    }
    checkpoints = config["checkpoints"]
    rounds = {}
    importance = []
    for name, spec in experiments.items():
        rounds_limit = max(checkpoints) if fixed_rounds is None else fixed_rounds[name]
        fit_x = model_features(fit_blocks, spec["blocks"])
        valid_x = model_features(valid_blocks, spec["blocks"])
        model = fit_model(spec, fit_x, fit, rounds_limit, threads)
        if fixed_rounds is None:
            score, iteration, predictions = choose_rounds(model, spec, valid_x, valid, checkpoints)
        else:
            iteration = rounds_limit
            predictions = predict_at(model, spec["model"], valid_x, iteration)
            score = NDCG(valid).mean(predictions)
            values = model.feature_importances_
            if spec["model"].startswith("catboost") and np.ndim(values) != 1:
                values = model.get_feature_importance(type="PredictionValuesChange")
            if np.ndim(values) == 1 and len(values) == len(fit_x.columns):
                importance.extend(
                    {"experiment": name, "feature": feature, "importance": float(value)}
                    for feature, value in zip(fit_x.columns, values)
                    if np.isfinite(value)
                )
        rounds[name] = iteration
        valid_scores[name] = predictions
        print(f"  {name}: {score:.6f} ({iteration} iterations)", flush=True)
    return valid_scores, rounds, importance


def evaluate(train, test, config, threads, out):
    print("Profiling data", flush=True)
    write_json(out / "data_profile.json", describe(train, test))
    semantic = semantic_data(config, train, test, threads)
    fit_semantic = None if semantic is None else semantic[0]
    evaluation = []
    development = []
    iterations = {name: [] for name in config["experiments"]}
    windows = list(validation_windows(train, test, config["folds"]))
    for fold, (window, fit_mask, valid_mask) in enumerate(windows[:-1], 1):
        fit, valid = train.loc[fit_mask], train.loc[valid_mask]
        metric = NDCG(valid)
        print(
            f"Development {fold}: {window.tolist()} | {metric.active.sum()} scored searches "
            f"| pCTR {metric.mean(baseline_scores(valid)):.6f}",
            flush=True,
        )
        scores, rounds, _ = fold_predictions(config, fit, valid, fit_semantic, threads)
        for name, value in rounds.items():
            iterations[name].append(value)
        for name, prediction in scores.items():
            evaluation.append(
                {
                    "split": f"dev_{fold}",
                    "days": " ".join(map(str, window)),
                    "experiment": name,
                    "ndcg10": metric.mean(prediction),
                    "iterations": rounds.get(name),
                    "active_searches": int(metric.active.sum()),
                }
            )
        development.append((valid[KEYS], metric, scores))
        pd.DataFrame(evaluation).to_csv(out / "metrics.csv", index=False)

    members, dev_score = choose_experiment(development)
    fixed = {name: int(np.median(values)) for name, values in iterations.items()}
    for index, (row, (valid, metric, scores)) in enumerate(zip(windows[:-1], development), 1):
        window, _, _ = row
        evaluation.append(
            {
                "split": f"dev_{index}",
                "days": " ".join(map(str, window)),
                "experiment": "selected",
                "ndcg10": metric.mean(blend(valid, scores, members)),
                "iterations": None,
                "active_searches": int(metric.active.sum()),
            }
        )

    window, fit_mask, valid_mask = windows[-1]
    fit, holdout = train.loc[fit_mask], train.loc[valid_mask]
    metric = NDCG(holdout)
    print(
        f"Holdout: {window.tolist()} | selected {members} | development {dev_score:.6f}", flush=True
    )
    scores, _, importance = fold_predictions(config, fit, holdout, fit_semantic, threads, fixed)
    scores["selected"] = blend(holdout, scores, members)
    for name, prediction in scores.items():
        evaluation.append(
            {
                "split": "holdout",
                "days": " ".join(map(str, window)),
                "experiment": name,
                "ndcg10": metric.mean(prediction),
                "iterations": fixed.get(name),
                "active_searches": int(metric.active.sum()),
            }
        )
    table, errors = slices(holdout, scores["pctr"], scores["selected"], fit.item_id.unique())
    pd.DataFrame(evaluation).to_csv(out / "metrics.csv", index=False)
    table.to_csv(out / "slices.csv", index=False)
    errors.to_csv(out / "holdout_searches.csv")
    if importance:
        (
            pd.DataFrame(importance)
            .sort_values(["experiment", "importance"], ascending=[True, False])
            .to_csv(out / "feature_importance.csv", index=False)
        )
    selection = {
        "members": members,
        "config": config,
        "iterations": fixed,
        "development_ndcg10": dev_score,
        "holdout_ndcg10": metric.mean(scores["selected"]),
        "holdout_pctr_ndcg10": metric.mean(scores["pctr"]),
        "holdout_delta_ci95": paired_interval(errors.delta.to_numpy()),
        "holdout_days": [int(day) for day in window],
    }
    write_json(out / "selection.json", selection)
    print(f"Selected holdout NDCG@10: {selection['holdout_ndcg10']:.6f}", flush=True)
    return selection, semantic


def train_predict(train, test, selection, semantic, threads):
    config = selection["config"]
    experiments = config["experiments"]
    members = selection["members"]
    scores = {}
    if "file_order" in members:
        scores["file_order"] = np.zeros(len(test))
    if "pctr" in members:
        scores["pctr"] = baseline_scores(test)
    if set(members) <= scores.keys():
        return blend(test, scores, members)

    blocks = {
        block for name in members if name in experiments for block in experiments[name]["blocks"]
    }
    if "lexical" in members:
        blocks.add("lexical")
    fit_blocks, test_blocks = build_features(train, test, blocks, config["history_lag"], threads)
    if "semantic" in blocks:
        if semantic is None:
            semantic = semantic_data(config, train, test, threads)
        fit_blocks["semantic"], test_blocks["semantic"] = semantic
    if "lexical" in members:
        scores["lexical"] = test_blocks["lexical"]["idf_recall"].to_numpy(dtype=float)
    for name in members.keys() & experiments.keys():
        print(f"Final fit: {name}", flush=True)
        spec = experiments[name]
        rounds = selection["iterations"][name]
        features = model_features(fit_blocks, spec["blocks"])
        model = fit_model(spec, features, train, rounds, threads)
        scores[name] = predict_at(
            model, spec["model"], model_features(test_blocks, spec["blocks"]), rounds
        )
    return blend(test, scores, members)


def write_submission(data, out, test, scores, packer, packed_sample):
    import importlib.util

    template = data / "sample_submission.csv"
    keys = test[KEYS]
    submission = keys.assign(score=np.asarray(scores, dtype=float))
    loader = importlib.util.spec_from_file_location("official_packer", packer)
    if loader is None or loader.loader is None:
        raise ValueError(f"Unable to load official packer at {packer}")
    official = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(official)
    if template.exists():
        sample = pd.read_csv(template, dtype={key: "string" for key in KEYS}, keep_default_na=False)
        submission = official.align_predictions(sample[KEYS], submission)
    csv_path = out / "submission.csv"
    working_csv = out / ".submission.csv.tmp"
    try:
        submission.to_csv(working_csv, index=False)
        written = pd.read_csv(
            working_csv,
            dtype={key: "string" for key in KEYS},
            keep_default_na=False,
            float_precision="round_trip",
        )
        compact = official.pack_submission(official.align_predictions(keys, written))
        verify_packed(compact, keys, official, packed_sample)
        working_csv.replace(csv_path)
    finally:
        working_csv.unlink(missing_ok=True)

    _, fingerprint, _ = compact.splitlines()
    sizes = keys.groupby("search_id", sort=True).size().to_numpy()
    packed_path = out / "submission-top10.txt"
    packed_path.write_text(compact, encoding="ascii")
    positions = int(np.minimum(sizes, official.CUTOFF).sum())
    write_json(
        out / "submission_check.json",
        {
            "candidate_rows": len(keys),
            "searches": len(sizes),
            "packed_positions": positions,
            "fingerprint": fingerprint,
            "checked_against_packed_sample": packed_sample is not None,
            "used_csv_template": template.exists(),
        },
    )
    print(f"{packed_path}: {len(compact):,} bytes, {positions:,} positions", flush=True)


def verify_packed(compact, keys, official, packed_sample):
    import base64
    import zlib

    header, fingerprint, payload = compact.splitlines()
    if packed_sample is not None:
        sample_header, sample_fingerprint, _ = packed_sample.read_text(
            encoding="ascii"
        ).splitlines()
        if (header, fingerprint) != (sample_header, sample_fingerprint):
            raise ValueError("Test key fingerprint differs from the packed sample")

    sizes = keys.groupby("search_id", sort=True).size().to_numpy()
    fmt = official.index_format(sizes.max())
    decoded = np.frombuffer(
        zlib.decompress(base64.b64decode(payload, validate=True)), dtype=official.INDEX_DTYPES[fmt]
    )
    top_sizes = np.minimum(sizes, official.CUTOFF)
    if len(decoded) != top_sizes.sum() or (decoded >= np.repeat(sizes, top_sizes)).any():
        raise ValueError("Packed positions do not match test groups")
    offsets = np.cumsum(sizes) - sizes
    if len(np.unique(np.repeat(offsets, top_sizes) + decoded)) != len(decoded):
        raise ValueError("Packed results contain repeated picks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["profile", "evaluate", "submit", "run"])
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--config", default=Path("configs/default.json"), type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--packer", default=Path("pack_submission.py"), type=Path)
    parser.add_argument("--packed-sample", type=Path)
    parser.add_argument("--threads", default=2, type=int)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command == "submit" and args.selection is None:
        parser.error("submit requires --selection")
    train, test = read_data(args.data)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.command == "profile":
        write_json(args.out / "data_profile.json", describe(train, test))
        return
    selection, semantic = None, None
    if args.command in {"run", "evaluate"}:
        selection, semantic = evaluate(
            train, test, read_config(args.config), args.threads, args.out
        )
    if args.command == "evaluate":
        return
    if args.command == "submit":
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
    scores = train_predict(train, test, selection, semantic, args.threads)
    write_submission(args.data, args.out, test, scores, args.packer, args.packed_sample)


if __name__ == "__main__":
    main()
