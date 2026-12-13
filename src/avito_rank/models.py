"""Fit pointwise and listwise models and choose rounds with challenge NDCG."""

import numpy as np
import pandas as pd

from .metric import NDCG, group_sizes


def model_features(blocks: dict[str, pd.DataFrame], names: list[str]):
    return pd.concat([blocks[name] for name in names], axis=1, copy=False)


def fit_model(spec, features, frame, rounds, threads):
    params = dict(spec.get("params", {}))
    if spec.get("informative_only", True):
        labels = frame.target.groupby(frame.search_id, sort=False)
        informative = labels.transform("min").ne(labels.transform("max"))
        if not informative.any():
            raise ValueError("No fitting searches with different relevance levels")
        frame, features = frame.loc[informative], features.loc[informative]
    engine = spec["model"]
    if engine.startswith("catboost"):
        from catboost import CatBoostRanker, CatBoostRegressor

        defaults = dict(
            iterations=rounds,
            learning_rate=0.08,
            depth=7,
            random_seed=42,
            thread_count=threads,
            verbose=False,
            allow_writing_files=False,
        )
        defaults.update(params)
        rank_losses = {
            "catboost_yeti": "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
            "catboost_classic": "YetiRank",
            "catboost_softmax": "QuerySoftMax",
            "catboost_query_rmse": "QueryRMSE",
        }
        if engine in rank_losses:
            model = CatBoostRanker(loss_function=rank_losses[engine], **defaults)
            model.fit(features, frame.target, group_id=frame.search_id)
        elif engine == "catboost_reg":
            model = CatBoostRegressor(loss_function="RMSE", **defaults)
            model.fit(features, NDCG(frame).normalized_targets())
        else:
            raise ValueError(f"Unknown model {engine}")
        return model

    if engine == "lambdarank":
        from lightgbm import LGBMRanker

        defaults = dict(
            n_estimators=rounds,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=60,
            reg_lambda=2.0,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=threads,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        defaults.update(params)
        model = LGBMRanker(
            objective="lambdarank",
            label_gain=[0, 1, 2, 3],
            lambdarank_truncation_level=13,
            **defaults,
        )
        model.fit(features, frame.target, group=group_sizes(frame.search_id))
        return model

    raise ValueError(f"Unknown model {engine}")


def predict_at(model, engine, features, rounds):
    if engine.startswith("catboost"):
        return np.asarray(model.predict(features, ntree_end=rounds), dtype=float)
    return np.asarray(model.predict(features, num_iteration=rounds), dtype=float)


def choose_rounds(model, spec, features, validation, checkpoints):
    engine = spec["model"]
    metric = NDCG(validation)
    results = []
    for rounds in checkpoints:
        scores = predict_at(model, engine, features, rounds)
        results.append((metric.mean(scores), rounds, scores))
    return max(results, key=lambda result: (result[0], -result[1]))


def baseline_scores(frame):
    return frame.pctr.fillna(-1).to_numpy(dtype=np.float64)


def rank_scores(frame, scores):
    series = pd.Series(scores, index=frame.index)
    return series.groupby(frame.search_id, sort=False).rank(pct=True).to_numpy()
