"""Cache daily inputs for repeated CPU experiments, preserving whole searches."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .context import daily_features, repeats
from .data import read_candidates
from .stress import partition_searches


def save_day(frame, folder, target, seed):
    day = int(frame.day.iloc[0])
    print(f"Building day {day} for {len(frame):,} rows", flush=True)
    fixed, context = daily_features(frame)
    blocks = [fixed, context]
    if "target" in frame and day >= 2:
        pools = partition_searches(frame, target, seed)
        sparse = pd.concat([repeats(part) for _, part in frame.groupby(pools)]).reindex(frame.index)
        blocks.append(sparse.add_prefix("sparse_"))
    values = pd.concat(blocks, axis=1)
    meta = frame[["search_id", "item_id", "day"]].copy()
    if "target" in frame:
        meta["target"] = frame.target
        target_group = frame.groupby("search_id", sort=False).target
        keep = target_group.transform("max").gt(0)
        values = values.loc[keep]
        meta = meta.loc[keep]
    path = folder / f"features_{day}.npz"
    key_path = folder / f"keys_{day}.csv.gz"
    temporary = path.with_suffix(".tmp.npz")
    meta.to_csv(key_path, index=False)
    np.savez(
        temporary,
        features=values.to_numpy(dtype=np.float32),
        columns=values.columns.to_numpy(dtype=str),
    )
    temporary.replace(path)


def read_day(folder, day, sparse=False):
    meta = pd.read_csv(folder / f"keys_{day}.csv.gz", dtype={"search_id": str, "item_id": str})
    with np.load(folder / f"features_{day}.npz") as bundle:
        features = pd.DataFrame(bundle["features"], columns=bundle["columns"])
    sparse_cols = [key for key in features if key.startswith("sparse_")]
    if sparse:
        if not sparse_cols:
            raise ValueError("No sparse version for this day")
        for column in sparse_cols:
            features[column.removeprefix("sparse_")] = features[column]
    return meta, features.drop(columns=sparse_cols)


def prepare(data, folder, seed=42):
    folder.mkdir(parents=True, exist_ok=True)
    test = read_candidates(data / "test.csv.gz", False)
    target = test.duplicated(["day", "item_id"], keep=False).mean()
    del test
    for split in ("train", "test"):
        frame = read_candidates(data / f"{split}.csv.gz", split == "train")
        for day in sorted(frame.day.unique()):
            save_day(frame.loc[frame.day.eq(day)].reset_index(drop=True), folder, target, seed)
        del frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("runs/daily"))
    args = parser.parse_args()
    prepare(args.data, args.cache)
