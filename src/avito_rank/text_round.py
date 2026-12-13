"""Frozen multilingual E5 and cache-compatible product features."""

import gc

import numpy as np
import pandas as pd

from .checkpoints import Checkpoints, feature_array, read_block
from .data import KEYS
from .prepare_trials import load_day
from .products import product_features

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CHUNK = 32768


class TextStore(Checkpoints):
    """Файлы из первого опыта только читаем. Пересчёт пишем в новую папку."""

    def __init__(self, drive, local, previous):
        if drive.resolve() == previous.resolve():
            raise ValueError("Нужны разные папки для двух опытов.")
        super().__init__(drive, local)
        self.previous = previous

    def ready(self, name):
        if super().ready(name):
            return True
        if not (
            name.startswith(("d0_", "d1_", "d2_", "d3_", "d4_"))
            or name.endswith(("_base.txt", "_ridge.txt", "_cold.txt"))
        ):
            return False
        return self.restore(name, self.previous)


class E5Encoder:
    """Среднее по токенам без padding и нормировка к единичной длине."""

    def __init__(self, batch_size, log, device="cuda", model_path=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("В Colab выберите ускоритель T4 и снова выполните все ячейки.")
        self.device = device
        self.batch_size = batch_size
        self.log = log
        self.torch = torch
        source = model_path or MODEL_ID
        opts = {} if model_path else {"revision": MODEL_REVISION}
        log.info("Загружаю %s на %s", source, device)
        self.tokenizer = AutoTokenizer.from_pretrained(source, **opts)
        self.model = AutoModel.from_pretrained(source, use_safetensors=True, **opts).eval()
        if device == "cuda":
            self.model.half()
            log.info("GPU (%s)", torch.cuda.get_device_name(0))
        self.model.to(device)

    def batch(self, texts):
        torch = self.torch
        with torch.inference_mode():
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=64,
                pad_to_multiple_of=8,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**encoded).last_hidden_state.float()
            mask = encoded.attention_mask.unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(mean, dim=1).cpu().numpy()

    def encode(self, texts, role):
        order = np.argsort([len(t) for t in texts], kind="stable")
        vectors = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        start = 0
        while start < len(texts):
            indices = order[start : start + self.batch_size]
            try:
                vectors[indices] = self.batch([f"{role}: {texts[i]}" for i in indices])
                start += len(indices)
            except self.torch.cuda.OutOfMemoryError:
                if self.batch_size <= 8:
                    raise
                self.batch_size //= 2
                self.log.warning("Мало видеопамяти. Уменьшаю батч до %d", self.batch_size)
            else:
                continue
            self.torch.cuda.empty_cache()
        return vectors

    def similarity(self, texts):
        qi, queries = pd.factorize(texts["query"], sort=False)
        ti, titles = pd.factorize(texts.title, sort=False)
        q = self.encode(queries, "query")
        t = self.encode(titles, "passage")
        scores = np.einsum("ij,ij->i", q[qi], t[ti])
        if not np.isfinite(scores).all():
            raise ValueError("Некорректная оценка E5. Повторите текущий блок.")
        scores[texts["query"].eq("") | texts.title.eq("")] = np.nan
        return scores


def cosine_features(texts, values):
    """Ранги считаем только после объединения всех частей одной выдачи."""
    score = pd.Series(values, dtype="float32")
    groups = score.groupby(texts.search_id, sort=False)
    mean = groups.transform("mean")
    scale = groups.transform("std").clip(lower=0.01)
    return pd.DataFrame(
        {
            "e5_cosine": score,
            "e5_rank": groups.rank(pct=True),
            "e5_from_best": score - groups.transform("max"),
            "e5_from_mean": score - mean,
            "e5_z": (score - mean) / scale,
            "e5_spread": scale,
        },
        dtype="float32",
    )


def align_texts(raw, cache_path):
    with np.load(cache_path) as bundle:
        keys = pd.DataFrame({key: bundle[key] for key in KEYS})
    aligned = keys.merge(raw, on=KEYS, how="left", sort=False, validate="one_to_one")
    if aligned.title.isna().any() or aligned["query"].isna().any():
        raise ValueError("Не все тексты совпали с ключами первого опыта.")
    for key in ("query", "title"):
        aligned[key] = aligned[key].str.replace("[скрыто]", " ", regex=False).str.strip()
    return aligned


def prepare_text(
    store, data, train, batch_size=256, want_e5=True, want_attr=True, encoder_factory=E5Encoder
):
    days = range(5) if train else range(8, 13)
    pending = [
        d
        for d in days
        if (want_e5 and not store.ready(f"e5_{d}.npz"))
        or (want_attr and not store.ready(f"attr_{d}.npz"))
    ]
    if not pending:
        store.log.info("Текстовые признаки уже готовы")
        return

    filename = "train.csv.gz" if train else "test.csv.gz"
    store.log.info("Читаю запросы и заголовки из %s", filename)
    raw = pd.read_csv(
        data / filename,
        usecols=KEYS + ["day", "query", "title"],
        dtype={k: str for k in KEYS},
        keep_default_na=False,
    )
    encoder = None
    for day in pending:
        part = raw.loc[raw.day.eq(day), KEYS + ["query", "title"]]
        texts = align_texts(part, store.local / f"d{day}_base.npz")
        store.log.info("День %d, %d пар", day, len(texts))
        if want_attr:
            store.arrays(
                f"attr_{day}.npz",
                lambda texts=texts: feature_array(product_features(texts), slice(None)),
            )
        if want_e5 and not store.ready(f"e5_{day}.npz"):
            pieces = []
            for start in range(0, len(texts), CHUNK):
                name = f"cosine_{day}_{start}.npz"
                if not store.ready(name):
                    if encoder is None:
                        encoder = encoder_factory(batch_size, store.log)
                    chunk = texts.iloc[start : start + CHUNK]
                    store.arrays(
                        name,
                        lambda chunk=chunk, encoder=encoder: dict(cosine=encoder.similarity(chunk)),
                    )
                with np.load(store.local / name) as piece:
                    pieces.append(piece["cosine"])
            values = np.concatenate(pieces)
            if len(values) != len(texts):
                raise ValueError("Потеряны строки при сборке косинусов E5.")
            store.arrays(
                f"e5_{day}.npz",
                lambda texts=texts, values=values: feature_array(
                    cosine_features(texts, values), slice(None)
                ),
            )
        del texts, part
        gc.collect()
    if encoder is not None:
        torch = encoder.torch
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def extended_day(store, day, sparse=False, ridge=True, e5=True, attr=True):
    meta, table, fixed, base = load_day(store, day, sparse, ridge, affine=False)
    blocks = [table]
    for name, enabled in [("e5", e5), ("attr", attr)]:
        if enabled:
            block = read_block(store.local / f"{name}_{day}.npz")
            if len(block) != len(meta):
                raise ValueError(f"День {day}, несовместимые кеши")
            blocks.append(block)
    result = pd.concat(blocks, axis=1)
    if e5:
        result["e5_vs_pctr"] = result.e5_rank - result.pctr_rank
        result["e5_vs_words"] = result.e5_rank - result.word_recall_percentile
        result["e5_semantic_only"] = result.e5_cosine * (1 - result.stem_recall)
    return meta, result, fixed, base
