"""Four additions to the fixed listwise baseline."""

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .features import normalize


def ridge_half(frame, fold):
    """Учимся на одних товарах, предсказываем для других. Метки действий не нужны."""
    items = frame.groupby("item_id", sort=False).agg(
        title=("title", "first"),
        category=("category", "first"),
        price=("price", "median"),
        pctr=("pctr", "mean"),
        age=("item_age_days", "median"),
    )
    buckets = pd.util.hash_pandas_object(items.index, index=False).to_numpy() % 2
    held = buckets == fold
    if not held.any() or held.all():
        raise ValueError("Для Ridge нужны товары в обеих половинах.")

    titles = items.title.map(normalize)
    # Хеширование ограничивает память. Вторая копия слов привязана к категории.
    words = [
        f"cat_{cat} {title} " + " ".join(f"{cat}_{word}" for word in title.split())
        for cat, title in zip(items.category, titles)
    ]
    word_hash = HashingVectorizer(
        n_features=2**18, dtype=np.float32, token_pattern=r"(?u)\b\w+\b", lowercase=False
    )
    char_hash = HashingVectorizer(
        analyzer="char", ngram_range=(3, 4), n_features=2**18, dtype=np.float32, lowercase=False
    )
    x = hstack([word_hash.transform(words), char_hash.transform(titles)], format="csr")
    y = np.column_stack(
        [
            np.log1p(items.price.clip(lower=0)),
            np.log(items.pctr.clip(lower=1e-5)),
            np.log1p(items.age.clip(lower=0)),
        ]
    )
    center = y[~held].mean(axis=0)
    model = Ridge(alpha=4, solver="lsqr", fit_intercept=False, max_iter=25, tol=0.002)
    with threadpool_limits(limits=1):
        model.fit(x[~held], y[~held] - center)
        predicted = model.predict(x[held]) + center
    return np.flatnonzero(held), predicted


def ridge_features(frame, halves):
    codes, items = pd.factorize(frame.item_id, sort=False)
    predictions = np.full((len(items), 3), np.nan, dtype=np.float32)
    for indices, values in halves:
        predictions[indices] = values
    if not np.isfinite(predictions).all():
        raise ValueError("Есть товары без прогноза Ridge.")

    actual = [
        np.log1p(frame.price.clip(lower=0)),
        np.log(frame.pctr.clip(lower=1e-5)),
        np.log1p(frame.item_age_days.clip(lower=0)),
    ]
    result = {}
    for j, name in enumerate(("price", "pctr", "age")):
        expected = predictions[codes, j]
        residual = actual[j] - expected
        group = residual.groupby(frame.search_id, sort=False)
        result[f"typical_{name}"] = expected
        result[f"unexpected_{name}"] = residual
        result[f"unexpected_{name}_rank"] = group.rank(pct=True)
        result[f"unexpected_{name}_centered"] = residual - group.transform("median")
    return pd.DataFrame(result, index=frame.index, dtype="float32")


def affine_features(frame):
    """Переносим pCTR между выдачами, исключая оцениваемое объявление из опор."""
    columns = ["affine_gap", "affine_peak", "affine_low", "affine_slope", "affine_support"]
    empty = pd.DataFrame(np.nan, index=frame.index, columns=columns, dtype="float32")
    prob = frame.pctr.to_numpy(dtype=float).clip(1e-5, 1 - 1e-5)
    item = pd.factorize(frame.item_id, sort=False)[0]
    count = np.bincount(item)[item]
    rows = pd.DataFrame(
        {
            "row": np.arange(len(frame)),
            "search": pd.factorize(frame.search_id)[0],
            "item": item,
            "z": np.log(prob / (1 - prob)),
        }
    )
    # У сверхпопулярных товаров число пар растёт квадратично.
    rows = rows.loc[(count >= 2) & (count <= 24)]
    pairs = rows.merge(rows, on="item", suffixes=("_a", "_b"))
    pairs = pairs.loc[pairs.search_a != pairs.search_b].copy()
    if pairs.empty:
        return empty

    pairs["xx"] = pairs.z_b**2
    pairs["xy"] = pairs.z_a * pairs.z_b
    by_pair = pairs.groupby(["search_a", "search_b"], sort=False)
    n = by_pair.item.transform("size") - 1
    cols = ["z_a", "z_b", "xx", "xy"]
    totals = by_pair[cols].transform("sum") - pairs[cols]
    valid = n >= 3
    if not valid.any():
        return empty
    n, totals, pairs = n[valid], totals[valid], pairs[valid]
    mean_x, mean_y = totals.z_b / n, totals.z_a / n
    variance = (totals.xx - n * mean_x**2).clip(lower=0)
    covariance = totals.xy - n * mean_x * mean_y
    # Регуляризация тянет наклон к 1, когда значения опор почти одинаковы.
    slope = ((covariance + 0.5) / (variance + 0.5)).clip(0.25, 4)
    gap = pairs.z_a - mean_y - slope * (pairs.z_b - mean_x)
    weight = n / (n + 4)
    stats = pd.DataFrame(
        dict(row=pairs.row_a, gap=gap, weighted=gap * weight, slope=slope * weight, w=weight)
    )
    grouped = stats.groupby("row", sort=False)
    total = grouped.w.sum()
    result = pd.DataFrame(
        {
            "affine_gap": grouped.weighted.sum() / total,
            "affine_peak": grouped.gap.max(),
            "affine_low": grouped.gap.min(),
            "affine_slope": grouped.slope.sum() / total,
            "affine_support": np.log1p(total),
        }
    )
    result = result.reindex(range(len(frame)))
    result.index = frame.index
    return result.astype("float32")


def mining_mask(meta, features):
    """Оставляем все действия, сложные промахи pCTR и 30% остальных примеров."""
    # pCTR уже дан в задаче, поэтому ранги доступны даже для первого дня.
    generator = np.random.default_rng(42)
    keep_background = generator.random(len(meta)) < 0.30
    return meta.target.gt(0).to_numpy() | features.pctr_position.le(10).to_numpy() | keep_background


def mix_experts(full, cold, share):
    """В выдаче без повторов преобладает эксперт без признаков повторов."""
    weight = 0.20 + 0.80 * np.clip(np.asarray(share) / 0.20, 0, 1)
    return weight * full + (1 - weight) * cold
