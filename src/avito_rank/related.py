"""Estimate per-item pCTR changes across searches with overlapping candidates."""

import numpy as np
import pandas as pd


def _daily_residuals(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "related_peer_weight",
        "related_peer_residual",
        "related_peer_peak",
        "related_peer_exact_query_residual",
        "related_peer_positive_share",
    ]
    output = pd.DataFrame(np.nan, index=frame.index, columns=columns, dtype=np.float32)
    search_code, searches = pd.factorize(frame.search_id, sort=False)
    item_code, _ = pd.factorize(frame.item_id, sort=False)
    item_counts = np.bincount(item_code)
    sizes = np.bincount(search_code)
    queries = frame.groupby("search_id", sort=False)["query"].first().reindex(searches).to_numpy()
    rows = pd.DataFrame(
        {
            "row": np.arange(len(frame), dtype=np.int32),
            "search": search_code.astype(np.int32),
            "item": item_code.astype(np.int32),
            "log_pctr": np.log(frame.pctr.clip(lower=1e-7)).to_numpy(dtype=np.float32),
        }
    )
    rows = rows.loc[(item_counts[item_code] >= 2) & (item_counts[item_code] <= 16)]
    rows = rows.dropna(subset=["log_pctr"])
    pairs = rows.merge(rows, on="item", suffixes=("_a", "_b"))
    pairs = pairs.loc[pairs.search_a < pairs.search_b].copy()
    if pairs.empty:
        return output

    pairs["delta"] = pairs.log_pctr_a - pairs.log_pctr_b
    comparisons = pairs.groupby(["search_a", "search_b"], sort=False).delta
    pairs["overlap"] = comparisons.transform("size")
    pairs["sum_delta"] = comparisons.transform("sum")
    pairs = pairs.loc[pairs.overlap.ge(3)]
    if pairs.empty:
        return output

    overlap = pairs.overlap.to_numpy() - 1
    a, b = pairs.search_a.to_numpy(), pairs.search_b.to_numpy()
    union = sizes[a] + sizes[b] - overlap - 2
    same_query = (queries[a] == queries[b]) & (queries[a] != "")
    weights = (overlap / union) ** 2 * np.where(same_query, 2, 1)
    delta = pairs.delta.to_numpy()
    residual = delta - (pairs.sum_delta.to_numpy() - delta) / overlap

    row = np.r_[pairs.row_a.to_numpy(), pairs.row_b.to_numpy()]
    residual = np.r_[residual, -residual]
    weights = np.tile(weights, 2)
    query_weights = np.tile(same_query, 2) * weights
    size = len(frame)
    total = np.bincount(row, weights=weights, minlength=size)
    query_total = np.bincount(row, weights=query_weights, minlength=size)
    safe_total = np.where(total > 0, total, np.nan)
    safe_query_total = np.where(query_total > 0, query_total, np.nan)
    peak = np.full(size, -np.inf)
    np.maximum.at(peak, row, residual)
    output["related_peer_weight"] = np.log1p(total).astype(np.float32)
    output["related_peer_residual"] = (
        np.bincount(row, weights=weights * residual, minlength=size) / safe_total
    ).astype(np.float32)
    output["related_peer_peak"] = np.where(total > 0, peak, np.nan).astype(np.float32)
    output["related_peer_exact_query_residual"] = (
        np.bincount(row, weights=query_weights * residual, minlength=size) / safe_query_total
    ).astype(np.float32)
    output["related_peer_positive_share"] = (
        np.bincount(row, weights=weights * (residual > 0), minlength=size) / safe_total
    ).astype(np.float32)
    return output


def related_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Use only same-day input features, with the current item left out of alignment."""
    daily = [_daily_residuals(rows) for _, rows in frame.groupby("day", sort=False)]
    return pd.concat(daily).reindex(frame.index)
