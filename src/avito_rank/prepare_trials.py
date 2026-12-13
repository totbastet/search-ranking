"""One batch per day. Only action-bearing searches are kept for training."""

import gc

import numpy as np
import pandas as pd

from .challengers import affine_features, ridge_features, ridge_half
from .checkpoints import feature_array, read_block
from .context import daily_features, repeats
from .data import KEYS, read_candidates
from .stress import partition_searches


def blocks_for(day, use_ridge=True, use_affine=True):
    names = ["base"]
    if use_ridge:
        names.append("ridge")
    if use_affine:
        names.append("affine")
    if day in (2, 3, 4):
        names.append("sparse")
        if use_affine:
            names.append("sparse_affine")
    return names


def prepare_day(store, frame, day, coverage, use_ridge=True, use_affine=True):
    train = "target" in frame
    keep = (
        frame.groupby("search_id", sort=False).target.transform("max").gt(0)
        if train
        else np.ones(len(frame), dtype=bool)
    )
    meta = frame[KEYS + ["day"] + (["target"] if train else [])]
    inputs = frame.drop(columns="target", errors="ignore")
    store.log.info("День %d, %d показов, сохраняю %d строк", day, len(frame), sum(keep))

    def base():
        fixed, context = daily_features(inputs)
        data = feature_array(pd.concat([fixed, context], axis=1), keep)
        data["fixed_count"] = np.array(len(fixed.columns))
        data["search_id"] = np.asarray(meta.loc[keep, "search_id"], dtype=str)
        data["item_id"] = np.asarray(meta.loc[keep, "item_id"], dtype=str)
        if train:
            data["target"] = meta.loc[keep, "target"].to_numpy()
        return data

    store.arrays(f"d{day}_base.npz", base)
    if use_ridge and not store.ready(f"d{day}_ridge.npz"):
        predictions = []
        for fold in (0, 1):
            name = f"d{day}_ridge_fold{fold}.npz"

            def fit_half(part=fold):
                indices, values = ridge_half(inputs, part)
                return dict(indices=indices, values=values)

            store.arrays(name, fit_half)
            with np.load(store.local / name) as pred:
                predictions.append((pred["indices"], pred["values"]))
        store.arrays(
            f"d{day}_ridge.npz", lambda: feature_array(ridge_features(inputs, predictions), keep)
        )

    if use_affine:
        store.arrays(f"d{day}_affine.npz", lambda: feature_array(affine_features(inputs), keep))
    if day in (2, 3, 4):
        pools = partition_searches(inputs, coverage, seed=42)

        def sparse_block(function):
            parts = [function(part) for _, part in inputs.groupby(pools)]
            return feature_array(pd.concat(parts).reindex(inputs.index), keep)

        store.arrays(f"d{day}_sparse.npz", lambda: sparse_block(repeats))
        if use_affine:
            store.arrays(f"d{day}_sparse_affine.npz", lambda: sparse_block(affine_features))


def prepare_split(store, data, train=True, quick=False, use_ridge=True, use_affine=True):
    days = range(5) if train else range(8, 13)
    pending = []
    for day in days:
        names = blocks_for(day, use_ridge, use_affine)
        if all(store.ready(f"d{day}_{name}.npz") for name in names):
            store.log.info("День %d уже готов", day)
        else:
            pending.append(day)
    if not pending:
        return
    filename = "train.csv.gz" if train else "test.csv.gz"
    store.log.info("Читаю %s", filename)
    raw = read_candidates(data / filename, labeled=train)
    if set(raw.day.unique()) != set(days):
        raise ValueError(f"Неожиданные дни в {filename}")
    if quick:
        # Не дробим выдачи. Малый прогон проверяет исполнение, не качество повторов.
        bucket = pd.util.hash_pandas_object(raw.search_id, index=False) % 20
        raw = raw.loc[bucket == 0].copy()
    test_keys = pd.read_csv(
        data / "test.csv.gz", usecols=["day", "item_id"], dtype={"item_id": str}
    )
    coverage = test_keys.duplicated(["day", "item_id"], keep=False).mean()
    del test_keys
    for day in pending:
        frame = raw.loc[raw.day.eq(day)].reset_index(drop=True)
        prepare_day(store, frame, day, coverage, use_ridge, use_affine)
        del frame
        gc.collect()


def load_day(store, day, sparse=False, ridge=True, affine=True):
    with np.load(store.local / f"d{day}_base.npz") as data:
        meta = pd.DataFrame({key: data[key] for key in KEYS})
        if "target" in data:
            meta["target"] = data["target"]
        meta["day"] = day
        features = pd.DataFrame(data["values"], columns=data["columns"])
        fixed = list(features.columns[: int(data["fixed_count"])])
    prefix = f"d{day}_"
    if sparse:
        replacement = read_block(store.local / (prefix + "sparse.npz"))
        features[replacement.columns] = replacement
    parts = [features]
    if ridge:
        parts.append(read_block(store.local / (prefix + "ridge.npz")))
    if affine:
        suffix = "sparse_affine.npz" if sparse else "affine.npz"
        parts.append(read_block(store.local / (prefix + suffix)))
    if any(len(part) != len(meta) for part in parts):
        raise ValueError(f"Несогласованный кеш дня {day}. Проверьте версию запуска.")
    return meta, pd.concat(parts, axis=1), fixed, list(features.columns)
