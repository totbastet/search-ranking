"""Optional frozen multilingual E5 similarity with one encoding per text."""

import numpy as np
import pandas as pd

from .features import normalize


def prepare_semantics(train, test, model_name, batch_size, device, threads):
    import torch
    from sentence_transformers import SentenceTransformer
    from tqdm.auto import tqdm

    torch.set_num_threads(threads)
    resolved_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    encoder = SentenceTransformer(model_name, device=resolved_device, trust_remote_code=False)

    def encode(texts, prefix):
        embeddings = np.empty(
            (len(texts), encoder.get_sentence_embedding_dimension()), dtype=np.float16
        )
        chunk_size = 4096
        for start in tqdm(range(0, len(texts), chunk_size), desc=f"E5 {prefix}"):
            part = slice(start, start + chunk_size)
            embeddings[part] = encoder.encode(
                [f"{prefix}: {value}" for value in texts[part]],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return embeddings

    combined = pd.concat(
        [train[["search_id", "query", "title"]], test[["search_id", "query", "title"]]],
        ignore_index=True,
    )
    queries, unique_queries = pd.factorize(combined["query"].map(normalize), sort=False)
    titles, unique_titles = pd.factorize(combined.title.map(normalize), sort=False)
    query_vecs = encode(unique_queries, "query")
    title_vecs = encode(unique_titles, "passage")
    scores = np.empty(len(combined), dtype=np.float32)
    batch = 8192
    for start in range(0, len(combined), batch):
        part = slice(start, start + batch)
        scores[part] = np.einsum(
            "ij,ij->i", query_vecs[queries[part]], title_vecs[titles[part]], dtype=np.float32
        )
    scores[combined["query"].map(normalize).eq("") | combined.title.map(normalize).eq("")] = np.nan
    groups = pd.Series(scores).groupby(combined.search_id, sort=False)
    features = pd.DataFrame(
        {
            "e5_cosine": scores,
            "e5_rank": groups.rank(pct=True),
            "e5_gap": scores - groups.transform("max"),
        },
        dtype=np.float32,
    )
    return (
        features.iloc[: len(train)].set_axis(train.index),
        features.iloc[len(train) :].set_axis(test.index),
    )
