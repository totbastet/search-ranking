"""Within-day candidate features. All inputs here are available at scoring time."""

import re

import numpy as np
import pandas as pd

from .features import lexical_features, normalize, peer_features, tabular_features
from .related import related_features

PARTS = re.compile(r"\d+|[^\W\d_]+")


def token_match(query, title):
    query_parts = PARTS.findall(normalize(query))
    title_parts = PARTS.findall(normalize(title))
    numbers = {token for token in query_parts if token.isdigit()}
    title_numbers = {token for token in title_parts if token.isdigit()}
    q_pairs = set(zip(query_parts, query_parts[1:]))
    t_pairs = set(zip(title_parts, title_parts[1:]))
    return (
        len(numbers & title_numbers) / max(1, len(numbers)),
        len(numbers - title_numbers),
        len(title_numbers - numbers),
        len(q_pairs & t_pairs) / max(1, len(q_pairs)),
        len(set(query_parts) & set(title_parts)) / max(1, len(set(query_parts))),
    )


def search_context(frame, lexical):
    search = frame.search_id
    raw = frame.pctr
    positions = raw.groupby(search, sort=False).rank(ascending=False, method="min")
    local = [search, frame.location_id]
    price = np.log1p(frame.price.clip(lower=0))
    result = {
        "pctr_position": positions,
        "local_score_share": raw.groupby(local).transform("sum")
        / raw.groupby(search).transform("sum").clip(lower=1e-6),
        "price_vs_local": price - price.groupby(local).transform("median"),
        "price_vs_leaders": price
        - price.where(positions.le(5)).groupby(search).transform("median"),
        "seen_count": frame.user_item_views_7d.gt(0).groupby(search).transform("sum"),
        "title_in_search": raw.groupby([search, frame.title], sort=False).transform("size"),
        "category_code": pd.to_numeric(frame.category, errors="coerce"),
    }
    for column in ["char_dice", "stem_recall", "word_recall", "idf_recall", "edit_ratio"]:
        values = lexical[column]
        groups = values.groupby(search, sort=False)
        result[column + "_from_best"] = values - groups.transform("max")
        result[column + "_percentile"] = groups.rank(pct=True)
    for key, values in [("pctr", raw), ("price", price), ("age", np.log1p(frame.item_age_days))]:
        result[key + "_spread"] = values.groupby(search, sort=False).transform("std")
    parts = np.asarray(
        [token_match(q, t) for q, t in zip(frame["query"], frame.title)], dtype="float32"
    )
    for name, values in zip(
        ["digits_hit", "digits_missing", "digits_extra", "bigram_hit", "parts_hit"], parts.T
    ):
        result[name] = values
    return pd.DataFrame(result, index=frame.index, dtype="float32")


def exposure_context(frame):
    """Compare repeats at similar listing ages and repeated titles, without labels."""
    prob = frame.pctr.clip(1e-5, 1 - 1e-5)
    logit = np.log(prob / (1 - prob))
    adjusted = logit - logit.groupby(frame.search_id, sort=False).transform("mean")
    result = {"adjusted_logit": adjusted}
    by_item = frame.item_id
    for key, grouping in [("item", by_item), ("title", [frame.title, frame.category])]:
        grouped = logit.groupby(grouping, sort=False)
        count = grouped.transform("size") - 1
        result[key + "_support"] = count
        result[key + "_median_gap"] = logit - grouped.transform("median")
        result[key + "_score_spread"] = grouped.transform("std")
        result[key + "_adj_lift"] = adjusted - (
            adjusted.groupby(grouping, sort=False).transform("sum") - adjusted
        ) / count.where(count.gt(0))
    age = frame.item_age_days.astype(float) * 24
    ordered = pd.DataFrame({"age": age, "item": by_item, "logit": logit, "adj": adjusted})
    ordered = ordered.sort_values(["item", "age"], kind="stable")
    groups = ordered.groupby("item", sort=False)[["age", "logit", "adj"]]
    before = ordered[["age", "logit", "adj"]] - groups.shift(1)
    after = ordered[["age", "logit", "adj"]] - groups.shift(-1)
    near_before = before.age.fillna(np.inf) <= after.age.abs().fillna(np.inf)
    nearest = before.where(near_before, after, axis=0)
    for key, gap in [("prev", before), ("next", after), ("closest", nearest)]:
        result[key + "_hours"] = gap.age.abs()
        result[key + "_score_diff"] = gap.logit
        result[key + "_adjusted_diff"] = gap.adj
    return pd.DataFrame(result, index=frame.index, dtype="float32")


def daily_features(frame):
    """Compute text statistics from the unlabeled batch, with one day per batch."""
    lexical, _ = lexical_features(frame, frame.iloc[:0])
    fixed = pd.concat(
        [tabular_features(frame, frame), lexical, search_context(frame, lexical)], axis=1
    )
    return fixed, repeats(frame)


def repeats(frame):
    return pd.concat(
        [peer_features(frame), related_features(frame), exposure_context(frame)], axis=1
    )
