"""Tabular, lexical and past-label features for candidate reranking."""

import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
import snowballstemmer
from rapidfuzz import fuzz

from .data import CATEGORIES, NUMERIC
from .related import related_features

WORDS = re.compile(r"[^\W_]+")
MASK = re.compile(r"\[скрыто\]", re.IGNORECASE)
STEMMER = snowballstemmer.stemmer("russian")
HISTORY_KEYS = {
    "item": ["item_id"],
    "query": ["normalized_query"],
    "query_item": ["normalized_query", "item_id"],
    "category": ["category"],
    "category_location": ["category", "location_id"],
    "query_location": ["normalized_query", "location_id"],
}


@lru_cache(maxsize=100_000)
def normalize(value: str) -> str:
    return " ".join(WORDS.findall(MASK.sub(" ", value.lower()).replace("ё", "е")))


@lru_cache(maxsize=100_000)
def stem(token: str) -> str:
    return STEMMER.stemWord(token)


def trigrams(text: str) -> set[str]:
    padded = f" {text} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


LEXICAL_NAMES = [
    "query_words",
    "title_words",
    "query_chars",
    "title_chars",
    "exact_text",
    "phrase_in_title",
    "ordered_prefix",
    "word_recall",
    "word_jaccard",
    "stem_recall",
    "stem_jaccard",
    "idf_recall",
    "char_dice",
    "edit_ratio",
    "token_set_ratio",
    "query_number_count",
    "number_recall",
    "matching_prefix_fraction",
]


def lexical_row(query: str, title: str, idf: dict[str, float], unseen_idf: float):
    q_words, t_words = query.split(), title.split()
    q_set, t_set = set(q_words), set(t_words)
    q_stems, t_stems = {stem(w) for w in q_set}, {stem(w) for w in t_set}
    q_grams, t_grams = trigrams(query), trigrams(title)
    overlap = q_set & t_set
    q_numbers = {word for word in q_set if any(ch.isdigit() for ch in word)}
    q_weight = sum(idf.get(word, unseen_idf) for word in sorted(q_stems))
    return (
        len(q_words),
        len(t_words),
        len(query),
        len(title),
        bool(query and query == title),
        bool(query and f" {query} " in f" {title} "),
        bool(query and f"{title} ".startswith(f"{query} ")),
        len(overlap) / max(len(q_set), 1),
        len(overlap) / max(len(q_set | t_set), 1),
        len(q_stems & t_stems) / max(len(q_stems), 1),
        len(q_stems & t_stems) / max(len(q_stems | t_stems), 1),
        sum(idf.get(word, unseen_idf) for word in sorted(q_stems & t_stems)) / max(q_weight, 1),
        2 * len(q_grams & t_grams) / max(len(q_grams) + len(t_grams), 1),
        fuzz.ratio(query, title) / 100 if query and title else 0,
        fuzz.token_set_ratio(query, title) / 100 if query and title else 0,
        len(q_numbers),
        len(q_numbers & t_set) / max(len(q_numbers), 1),
        sum(any(t.startswith(q) for t in t_set) for q in q_set) / max(len(q_set), 1),
    )


def lexical_features(train: pd.DataFrame, apply: pd.DataFrame):
    """Estimate document frequencies on fit headlines, one per item/title pair."""
    documents = train[["item_id", "title"]].drop_duplicates()
    counts: Counter = Counter()
    for title, number in documents.title.value_counts().items():
        for word in {stem(w) for w in normalize(title).split()}:
            counts[word] += number
    idf = {
        word: float(np.log1p((len(documents) - count + 0.5) / (count + 0.5)))
        for word, count in counts.items()
    }
    unseen = float(np.log1p(2 * len(documents) + 1))

    @lru_cache(maxsize=65_536)
    def row(query: str, title: str):
        return lexical_row(normalize(query), normalize(title), idf, unseen)

    def transform(frame: pd.DataFrame):
        values = np.empty((len(frame), len(LEXICAL_NAMES)), dtype=np.float32)
        for i, (query, title) in enumerate(zip(frame["query"], frame["title"])):
            values[i] = row(query, title)
        return pd.DataFrame(values, columns=LEXICAL_NAMES, index=frame.index)

    return transform(train), transform(apply)


def tabular_features(train: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    numeric = [name for name in NUMERIC if name in train and name in frame]
    features = frame[numeric].copy()
    features["search_size"] = frame.groupby("search_id", sort=False).item_id.transform("size")
    features["query_missing"] = frame["query"].eq("")
    features["title_missing"] = frame["title"].eq("")
    features["title_masked"] = frame.title.str.contains(MASK, regex=True)
    features["location_share"] = (
        frame.groupby(["search_id", "location_id"], sort=False).item_id.transform("size")
        / features.search_size
    )
    for name in CATEGORIES:
        counts = train[name].value_counts()
        features[f"{name}_frequency"] = np.log1p(frame[name].map(counts).fillna(0).astype(float))
    for name in ["price", "item_age_days", "pctr"]:
        values = frame[name]
        groups = values.groupby(frame.search_id, sort=False)
        features[f"{name}_rank"] = groups.rank(pct=True)
        features[f"{name}_max_gap"] = values - groups.transform("max")
        features[f"{name}_from_median"] = np.log1p(values.clip(lower=0)) - np.log1p(
            groups.transform("median").clip(lower=0)
        )
    return features.astype(np.float32)


def history_features(train: pd.DataFrame, apply: pd.DataFrame, lag: int, smoothing: float):
    """Join cumulative counts by key using only labels available at each cutoff."""
    if lag < 2 or smoothing <= 0:
        raise ValueError("History requires lag >= 2 and positive smoothing")
    source = train.assign(normalized_query=train["query"].map(normalize))
    columns = ["item_id", "normalized_query", "category", "location_id", "day"]
    destination = pd.concat(
        [
            source[columns],
            apply.assign(normalized_query=apply["query"].map(normalize))[columns],
        ],
        ignore_index=True,
    )
    destination.loc[len(train) :, "day"] = apply.day.min()
    destination["day"] -= lag
    destination["row"] = np.arange(len(destination))
    source = source.assign(action=source.target.gt(0), contact=source.target.eq(3))
    priors = (
        source.groupby("day", sort=True)
        .agg(views=("target", "size"), action=("action", "sum"), contact=("contact", "sum"))
        .cumsum()
    )
    prior = priors.reindex(destination.day.to_numpy(), method="ffill").fillna(0)
    base_action = (prior.action.to_numpy() + 1) / (prior.views.to_numpy() + 2)
    base_contact = (prior.contact.to_numpy() + 1) / (prior.views.to_numpy() + 2)

    output = {}
    for prefix, keys in HISTORY_KEYS.items():
        history = (
            source.groupby(["day", *keys], sort=False, observed=True)
            .agg(views=("target", "size"), action=("action", "sum"), contact=("contact", "sum"))
            .reset_index()
            .sort_values("day", kind="stable")
        )
        if "normalized_query" in keys:
            history = history[history.normalized_query.ne("")]
        sums = history.groupby(keys, sort=False)[["views", "action", "contact"]].cumsum()
        history[sums.columns] = sums
        aligned = pd.merge_asof(
            destination[["row", "day", *keys]].sort_values("day", kind="stable"),
            history.assign(last_day=history.day),
            on="day",
            by=keys,
            direction="backward",
        ).sort_values("row")
        views, actions, contacts = aligned[["views", "action", "contact"]].fillna(0).to_numpy().T
        output[f"{prefix}_history_views"] = np.log1p(views)
        output[f"{prefix}_history_action"] = (actions + smoothing * base_action) / (
            views + smoothing
        )
        output[f"{prefix}_history_contact"] = (contacts + smoothing * base_contact) / (
            views + smoothing
        )
        output[f"{prefix}_history_recency"] = aligned.day - aligned.last_day
    result = pd.DataFrame(output, dtype=np.float32)
    return (
        result.iloc[: len(train)].set_axis(train.index),
        result.iloc[len(train) :].set_axis(apply.index),
    )


def peer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Contrast the current pctr with other appearances of the same item."""
    pctr = frame.pctr.astype(np.float64)
    log_pctr = np.log(pctr.clip(lower=1e-7))
    relative_log = log_pctr - log_pctr.groupby(frame.search_id, sort=False).transform("median")
    result = {}
    for name, keys in {
        "item_day": [frame.day, frame.item_id],
        "item_query_day": [frame.day, frame.item_id, frame["query"].map(normalize)],
    }.items():
        grouped = log_pctr.groupby(keys, sort=False)
        count = grouped.transform("count") - pctr.notna().astype("int8")
        mean_other = (grouped.transform("sum") - log_pctr.fillna(0)) / count.where(count > 0)
        relative_group = relative_log.groupby(keys, sort=False)
        mean_relative = (relative_group.transform("sum") - relative_log.fillna(0)) / count.where(
            count > 0
        )
        result[f"{name}_other_pctr_count"] = np.log1p(count)
        result[f"{name}_other_pctr_gap"] = log_pctr - mean_other
        result[f"{name}_relative_pctr_gap"] = relative_log - mean_relative
        result[f"{name}_pctr_rank"] = grouped.rank(pct=True).where(count > 0)
    repeated = pd.Series(result["item_day_other_pctr_count"], index=frame.index).gt(0)
    result["search_repeated_item_share"] = repeated.groupby(frame.search_id, sort=False).transform(
        "mean"
    )
    return pd.DataFrame(result, index=frame.index, dtype=np.float32)


def build_features(train: pd.DataFrame, apply: pd.DataFrame, blocks: set[str], lag: int, threads=2):
    train_blocks = {"tabular": tabular_features(train, train)}
    apply_blocks = {"tabular": tabular_features(train, apply)}
    if blocks & {"lexical", "expected"}:
        train_blocks["lexical"], apply_blocks["lexical"] = lexical_features(train, apply)
    if "expected" in blocks:
        from .expected import expected_pctr

        train_blocks["expected"] = expected_pctr(train, train_blocks, threads)
        apply_blocks["expected"] = expected_pctr(apply, apply_blocks, threads)
    if "peers" in blocks:
        train_blocks["peers"], apply_blocks["peers"] = peer_features(train), peer_features(apply)
    if "related" in blocks:
        train_blocks["related"], apply_blocks["related"] = (
            related_features(train),
            related_features(apply),
        )
    if "history" in blocks:
        train_blocks["history"], apply_blocks["history"] = history_features(train, apply, lag, 40)
    return train_blocks, apply_blocks
