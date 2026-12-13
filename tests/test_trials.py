import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank.challengers import affine_features, mining_mask, mix_experts, ridge_half
from avito_rank.checkpoints import Checkpoints
from avito_rank.trials import choose_candidate


class TrialTests(unittest.TestCase):
    def test_alignment_uses_only_other_items(self):
        # Одинаковый сдвиг на трёх опорах, дополнительный скачок у четвёртого товара.
        logits = np.array([0, 1, 2, 4, -1, 0, 1, 2], dtype=float)
        frame = pd.DataFrame(
            dict(
                search_id=list("aaaabbbb"), item_id=list("12341234"), pctr=1 / (1 + np.exp(-logits))
            ),
            index=range(5, 13),
        )
        aligned = affine_features(frame)
        self.assertAlmostEqual(aligned.loc[8, "affine_gap"], 1.0, places=5)
        self.assertAlmostEqual(aligned.loc[12, "affine_gap"], -1.0, places=5)
        self.assertTrue(affine_features(frame.iloc[:4]).isna().all().all())

    def test_ridge_never_learns_from_held_prices(self):
        items = [str(i) for i in range(20)]
        frame = pd.DataFrame(
            dict(
                item_id=items,
                title=["дом"] * 20,
                category="5",
                price=np.arange(20),
                item_age_days=10,
                pctr=0.1,
            )
        )
        held, before = ridge_half(frame, 0)
        frame.loc[held, "price"] = 1000000
        _, after = ridge_half(frame, 0)
        np.testing.assert_allclose(before, after)

    def test_background_sampling_keeps_actions_and_top_ten(self):
        labels = pd.DataFrame(dict(target=[0] * 38 + [1, 3]))
        features = pd.DataFrame(dict(pctr_position=np.arange(1, 41)))
        mask = mining_mask(labels, features)
        self.assertTrue(mask[:10].all() and mask[-2:].all())
        self.assertLess(mask.sum(), 40)
        np.testing.assert_allclose(
            mix_experts(np.ones(3), np.zeros(3), [0, 0.1, 0.2]), [0.2, 0.6, 1]
        )

    def test_selection_rejects_last_day(self):
        dev = pd.DataFrame(
            [
                dict(day=d, model=m, view=v, ndcg=s)
                for d in (2, 3)
                for v in ("full", "sparse")
                for m, s in (("base", 0.3), ("ridge", 0.31))
            ]
        )
        self.assertEqual(choose_candidate(dev)[1], "ridge")
        with self.assertRaises(ValueError):
            choose_candidate(dev.assign(day=4))

    def test_interruption_and_new_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Checkpoints(root / "drive", root / "first")
            with self.assertLogs("avito.experiments"), self.assertRaises(InterruptedError):
                with store.output("model.txt") as temp:
                    temp.write_text("half")
                    raise InterruptedError()
            self.assertFalse(store.ready("model.txt"))
            with store.output("model.txt") as temp:
                temp.write_text("done")
            resumed = Checkpoints(root / "drive", root / "second")
            self.assertTrue(resumed.ready("model.txt"))
            self.assertEqual((resumed.local / "model.txt").read_text(), "done")
            (resumed.drive / "model.txt").write_text("bad")
            self.assertFalse(Checkpoints(store.drive, root / "third").ready("model.txt"))
            for handler in list(store.log.handlers):
                handler.close()
                store.log.removeHandler(handler)
