import json
import re
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank.checkpoints import digest
from avito_rank.products import product_features
from avito_rank.text_round import TextStore, align_texts, cosine_features
from avito_rank.text_trials import METHODS, choose_text_method, conditional_score, confirmed


class TextRoundTests(unittest.TestCase):
    def test_colab_product_features_after_model_setup(self):
        # In Colab all cells share one namespace. Test features run after model setup.
        path = Path(__file__).resolve().parents[1] / "notebooks" / "avito_text_v2.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        scope = dict(lru_cache=lru_cache, re=re, np=np, pd=pd)
        for cell in notebook["cells"]:
            code = "".join(cell["source"])
            if cell["cell_type"] == "code" and code.startswith(
                ("ALIASES =", "def product_match(", "PARAMS =")
            ):
                exec(compile(code, cell["id"], "exec"), scope)

        data = pd.DataFrame([dict(search_id="a", query="айфон 13", title="Apple iPhone 13")])
        for _ in range(2):
            self.assertEqual(len(scope["required_models"]("hybrid")), 8)
            row = scope["product_features"](data).iloc[0]
            self.assertEqual(row.attr_brand_match, 1)
            self.assertEqual(row.attr_code_match, 1)

    def test_product_capacity_and_accessory(self):
        titles = ["Apple iPhone 13 256GB", "Айфон 13 128 гб", "Чехол для iPhone 13"]
        data = pd.DataFrame(dict(query="айфон 13 256 гб", search_id="a", title=titles))
        x = product_features(data)
        self.assertEqual(x.attr_size_conflict.tolist(), [0, 1, 0])
        self.assertEqual(x.attr_code_match.tolist(), [1, 1, 1])
        self.assertEqual(x.attr_accessory_extra.tolist(), [0, 0, 1])
        self.assertAlmostEqual(x.attr_relative_accessory_extra.sum(), 0.0, delta=1e-6)

    def test_units_and_brand_mismatch(self):
        data = pd.DataFrame(
            dict(
                search_id=["a", "b"],
                query=["диск 1 ТБ", "Samsung S23"],
                title=["диск 1024 гб", "Apple iPhone 12"],
            )
        )
        x = product_features(data)
        self.assertEqual(x.attr_size_match.iloc[0], 1)
        self.assertEqual(x.attr_brand_conflict.iloc[1], 1)

    def test_join_by_both_keys_and_rank_by_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "keys.npz"
            np.savez(file, search_id=["1", "1", "2"], item_id=["b", "a", "a"])
            raw = pd.DataFrame(
                dict(
                    search_id=["2", "1", "1"],
                    item_id=["a", "a", "b"],
                    query=["second", "first", "first"],
                    title=["x", "y", "z"],
                )
            )
            aligned = align_texts(raw, file)
            self.assertEqual(aligned.title.tolist(), ["z", "y", "x"])
            scores = cosine_features(aligned, [0.7, 0.8, 0.1])
            np.testing.assert_allclose(scores.e5_rank, [0.5, 1, 1])
            with self.assertRaises(ValueError):
                align_texts(raw.iloc[1:], file)

    def test_old_cache_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "old"
            old.mkdir()
            path = old / "d2_base.npz"
            path.write_bytes(b"test")
            (old / "d2_base.npz.sha256").write_text(digest(path))
            store = TextStore(root / "new", root / "local", old)
            self.assertTrue(store.ready(path.name))
            self.assertEqual((store.local / path.name).read_bytes(), b"test")
            self.assertFalse((old / "run.log").exists())
            self.assertFalse((store.drive / path.name).exists())
            for handler in list(store.log.handlers):
                handler.close()
                store.log.removeHandler(handler)

    def test_gates_both_or_neither(self):
        value = conditional_score(
            np.ones(4), np.full(4, 3), np.full(4, 5), [0.15, 0.16, 0.15, 0.16], [35, 35, 36, 36]
        )
        np.testing.assert_allclose(value, [1, 2, 3, 2.5])

    def test_selection_and_export(self):
        dev = pd.DataFrame(
            [
                dict(day=d, model=m, view=v, ndcg=0.31 if m == "e5" else 0.3)
                for m in METHODS
                for d in (2, 3)
                for v in ("full", "sparse")
            ]
        )
        table, winner = choose_text_method(dev)
        self.assertEqual(winner, "e5")
        with self.assertRaises(ValueError):
            choose_text_method(dev.assign(day=4))
        table = table.assign(sparse_gain=0.003, day4_delta=-0.001, wins=2)
        self.assertFalse(confirmed(table, "e5"))
        self.assertTrue(confirmed(table.assign(day4_delta=0.001), "e5"))
        self.assertFalse(confirmed(table.assign(day4_delta=0.001), "base"))
