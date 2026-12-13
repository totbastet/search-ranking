"""Read and validate the challenge files without changing identifier spelling."""

from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["search_id", "item_id"]
TEXT = ["query", "title"]
CATEGORIES = ["category", "location_id"]
USER_FEATURES = [
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
NUMERIC = ["price", "item_age_days", "pctr", *USER_FEATURES]
REQUIRED = [*KEYS, "day", *TEXT, *CATEGORIES, "price", "item_age_days", "pctr"]


def read_candidates(path: Path, labeled: bool) -> pd.DataFrame:
    columns = [*REQUIRED, "target"] if labeled else REQUIRED
    numeric_dtypes = {name: "float64" for name in ["day", "target", *NUMERIC]}
    frame = pd.read_csv(
        path,
        dtype={**{name: "string" for name in [*KEYS, *TEXT, *CATEGORIES]}, **numeric_dtypes},
        keep_default_na=False,
        na_values={name: [""] for name in numeric_dtypes},
    )
    absent = set(columns) - set(frame.columns)
    if absent:
        raise ValueError(f"{path}: missing columns {sorted(absent)}")
    if frame.empty or frame[KEYS].eq("").any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{path}: expected unique, nonempty candidate keys")
    for name in ["day", *NUMERIC, "target"]:
        if name not in frame:
            continue
        values = frame[name]
        if np.isinf(values).any():
            raise ValueError(f"{path}: infinite values in {name}")
        if name in {"day", "target"} and (values.isna().any() or (values % 1 != 0).any()):
            raise ValueError(f"{path}: expected integer {name}")
        if name == "target" and not values.isin([0, 1, 3]).all():
            raise ValueError(f"{path}: target outside {{0, 1, 3}}")
        dtype = {"day": "int32", "target": "int8"}.get(name, "float32")
        frame[name] = values.astype(dtype)

    frame = frame.sort_values(KEYS, ignore_index=True)
    if frame.groupby("search_id", sort=False)["day"].nunique().gt(1).any():
        raise ValueError(f"{path}: a search_id spans multiple days")
    return frame


def read_data(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = read_candidates(root / "train.csv.gz", labeled=True)
    test = read_candidates(root / "test.csv.gz", labeled=False)
    if train.search_id.drop_duplicates().isin(test.search_id).any():
        raise ValueError("Train and test share search_id values")
    if train.day.max() >= test.day.min():
        raise ValueError("Expected a chronological split with all train days preceding test")
    return train, test


def validation_windows(train: pd.DataFrame, test: pd.DataFrame, folds: int):
    """Reserve the latest window. Earlier windows train on all preceding days."""
    days = np.sort(train.day.unique())
    if folds < 2 or len(days) <= folds:
        raise ValueError("Need at least two validation windows and an earlier training day")
    width = min(len(test.day.unique()), (len(days) - 2) // folds)
    if width < 1:
        raise ValueError("Too few training days for the requested folds and embargo")

    for index in range(folds):
        end = len(days) - (folds - index - 1) * width
        window = days[end - width : end]
        fit = train.day.to_numpy() <= window[0] - 2
        if not fit.any():
            raise ValueError("First validation window leaves no labels after the one-day embargo")
        yield window, fit, train.day.isin(window).to_numpy()
