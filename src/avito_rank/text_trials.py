"""Paired experiments with three seeds, conditional mixing and temporal selection."""

import base64
import gc
import zlib

import lightgbm as lgb
import numpy as np
import pandas as pd

from .challengers import mix_experts
from .checkpoints import digest
from .data import KEYS
from .listwise import prior, train_ranker
from .metric import NDCG
from .prepare_trials import prepare_split
from .report import paired_interval
from .text_round import extended_day, prepare_text
from .trials import PARAMS, TREES

SEEDS = (73, 42, 137)
FAMILIES = ("base", "e5", "product", "joint")
METHODS = ("base", "e5", "product", "joint", "adaptive", "hybrid")


def required_models(method):
    if method == "compare":
        families = FAMILIES
    elif method in ("adaptive", "hybrid"):
        families = ("base", "joint") if method == "hybrid" else ("base",)
    else:
        families = (method,)
    jobs = [(family, seed) for family in families for seed in SEEDS]
    if method in ("compare", "adaptive", "hybrid"):
        jobs += [("ridge", 73), ("cold", 73)]
    return jobs


def columns_for(x, fixed, base):
    semantic = [k for k in x if k.startswith("e5_")]
    attrs = [k for k in x if k.startswith("attr_")]
    typical = [k for k in x if k.startswith(("typical_", "unexpected_"))]
    return {
        "base": base,
        "cold": fixed,
        "ridge": base + typical,
        "e5": base + semantic,
        "product": base + attrs,
        "joint": base + attrs + semantic,
    }


def fit_round(store, stage, days, method, threads):
    paths = {}
    for family, seed in required_models(method):
        # Имена трёх моделей совпадают с первой серией Colab.
        suffix = "" if seed == 73 else f"_{seed}"
        paths[family, seed] = f"{stage}_{family}{suffix}.txt"
    pending = [job for job, name in paths.items() if not store.ready(name)]
    if pending:
        store.log.info("%s, дни %s, осталось моделей %d", stage, list(days), len(pending))
        batches = [extended_day(store, d) for d in days]
        meta = pd.concat([b[0] for b in batches], ignore_index=True)
        x = pd.concat([b[1] for b in batches], ignore_index=True)
        columns = columns_for(x, *batches[0][2:])
        del batches
        for family, seed in pending:
            with store.output(paths[family, seed]) as path:

                def progress(env):
                    if (env.iteration + 1) % 20 == 0:
                        store.log.info("%s, seed %d, %d/%d", family, seed, env.iteration + 1, TREES)

                model = train_ranker(
                    meta,
                    x[columns[family]],
                    dict(PARAMS, seed=seed),
                    TREES,
                    threads,
                    callbacks=[progress],
                )
                model.save_model(str(path))
                del model
            gc.collect()
        del meta, x
    return {key: lgb.Booster(model_file=str(store.local / name)) for key, name in paths.items()}


def conditional_score(base, ridge, moe, share, size):
    """Мягкая поправка в двух заранее выбранных группах. Остальные выдачи остаются как есть."""
    many_repeats = np.asarray(share) > 0.15
    long_list = np.asarray(size) > 35
    count = many_repeats.astype(int) + long_list.astype(int)
    shift = many_repeats * (ridge - base) + long_list * (moe - base)
    return base + 0.5 * shift / np.maximum(count, 1)


def predict_round(models, x, threads):
    initial = prior(x)
    raw = {}
    for key, model in models.items():
        raw[key] = initial + model.predict(
            x[model.feature_name()], raw_score=True, num_threads=threads
        )
    scores = {}
    for family in FAMILIES:
        if (family, 73) in raw:
            scores[family] = np.mean([raw[family, s] for s in SEEDS], axis=0)
    if ("cold", 73) in raw:
        share = x.search_repeated_item_share.to_numpy()
        moe = mix_experts(raw["base", 73], raw["cold", 73], share)
        scores["adaptive"] = conditional_score(
            scores["base"], raw["ridge", 73], moe, share, x.search_size.to_numpy()
        )
        if "joint" in scores:
            scores["hybrid"] = 0.5 * (scores["adaptive"] + scores["joint"])
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Нечисловой прогноз в ранжировании.")
    return scores, raw


def evaluate_round(store, day, view, models, threads):
    meta, features, _, _ = extended_day(store, day, sparse=view == "sparse")
    scores, raw = predict_round(models, features, threads)
    metric = NDCG(meta)
    seed_rows = []
    for (family, seed), pred in raw.items():
        if family in FAMILIES:
            seed_rows.append(
                dict(day=day, view=view, model=family, seed=seed, ndcg=metric.mean(pred))
            )
    control = metric.per_search(scores["base"])
    old = metric.per_search(raw["base", 73])
    rows = []
    details = pd.DataFrame({"search_id": metric.searches, "base_73": old})
    for name in METHODS:
        values = metric.per_search(scores[name])
        details[name] = values
        delta = values - control
        low, high = paired_interval(delta)
        rows.append(
            dict(
                day=day,
                view=view,
                model=name,
                ndcg=values.mean(),
                delta=delta.mean(),
                vs_base73=(values - old).mean(),
                ci_low=low,
                ci_high=high,
                queries=len(values),
                misses=int((values == 0).sum()),
            )
        )
        store.log.info(
            "День %d, %s, %-9s %.6f (%+.6f)", day, view, name, values.mean(), delta.mean()
        )
    prefix = f"result_{day}_{view}"
    store.save_table(prefix + "_queries.csv", details)
    store.save_table(prefix + "_seeds.csv", pd.DataFrame(seed_rows))
    store.save_table(prefix + ".csv", pd.DataFrame(rows))


def compare_day(store, day, threads):
    views = ("full", "sparse")
    todo = [
        view
        for view in views
        if not all(
            store.ready(f"result_{day}_{view}{suffix}.csv") for suffix in ("", "_queries", "_seeds")
        )
    ]
    if todo:
        models = fit_round(store, f"day{day}", range(day - 1), "compare", threads)
        for view in todo:
            evaluate_round(store, day, view, models, threads)
    else:
        store.log.info("День %d, обе проверки готовы", day)
    return pd.concat(
        [pd.read_csv(store.local / f"result_{day}_{v}.csv") for v in views], ignore_index=True
    )


def choose_text_method(dev):
    if set(dev.day) != {2, 3}:
        raise ValueError("День 4 не участвует в выборе.")
    table = dev.groupby(["model", "view"]).ndcg.mean().unstack().reindex(METHODS)
    table["selection"] = 0.7 * table["sparse"] + 0.3 * table["full"]
    return table, table.selection.idxmax()


def run_comparison(store, threads):
    dev = pd.concat([compare_day(store, d, threads) for d in (2, 3)], ignore_index=True)
    table, chosen = choose_text_method(dev)
    store.save_json("selection.json", dict(model=chosen, days=[2, 3], seeds=SEEDS))
    store.log.info("По дням 2 и 3 выбран %s", chosen)
    check = compare_day(store, 4, threads)
    results = pd.concat([dev, check], ignore_index=True)
    seeds = pd.concat(
        [
            pd.read_csv(store.local / f"result_{d}_{v}_seeds.csv")
            for d in (2, 3, 4)
            for v in ("full", "sparse")
        ],
        ignore_index=True,
    )
    baseline = seeds.loc[seeds.model == "base"].pivot(
        index=["day", "view"], columns="seed", values="ndcg"
    )
    baseline.columns = [f"seed_{s}" for s in baseline.columns]
    baseline["ensemble"] = results[results.model == "base"].set_index(["day", "view"]).ndcg
    previous = store.previous / "metrics.csv"
    if previous.exists():
        last = pd.read_csv(previous)
        baseline["previous_73"] = last[last.model == "base"].set_index(["day", "view"]).ndcg
        baseline["replay_delta"] = baseline.seed_73 - baseline.previous_73
        if baseline.replay_delta.abs().max() > 1e-6:
            store.log.warning("Контроль seed 73 отличается от v1. Проверьте stability.csv.")
    summary = table.join(
        check.pivot(index="model", columns="view", values="ndcg").add_prefix("day4_")
    )
    sparse = results[results["view"] == "sparse"]
    summary["sparse_gain"] = sparse.groupby("model").delta.mean()
    summary["wins"] = sparse.delta.gt(0).groupby(sparse.model).sum()
    summary["day4_delta"] = check[check["view"] == "sparse"].set_index("model").delta
    summary["selected"] = summary.index == chosen
    summary = summary.sort_values("selection", ascending=False, kind="stable")
    for name, table in [
        ("metrics", results),
        ("seeds", seeds),
        ("stability", baseline.reset_index()),
        ("summary", summary.reset_index()),
    ]:
        store.save_table(name + ".csv", table)
    return summary, results, baseline, chosen


def confirmed(summary, chosen):
    row = summary.loc[chosen]
    return bool(
        chosen != "base" and row.sparse_gain >= 0.002 and row.wins >= 2 and row.day4_delta > 0
    )


def make_answer(store, data, recipe, packer, threads, batch_size):
    if recipe not in METHODS:
        raise ValueError(f"Допустимые варианты {METHODS}")
    csv_name, txt_name = f"submission_{recipe}.csv", f"submission-top10_{recipe}.txt"
    report = f"check_{recipe}.json"
    if all(store.ready(name) for name in (report, csv_name, txt_name)):
        return store.drive / txt_name

    ridge = recipe in ("adaptive", "hybrid")
    e5 = recipe in ("e5", "joint", "hybrid")
    attr = recipe in ("product", "joint", "hybrid")
    prepare_split(store, data, train=False, use_ridge=ridge, use_affine=False)
    prepare_text(store, data, False, batch_size, want_e5=e5, want_attr=attr)
    models = fit_round(store, "final", range(5), recipe, threads)
    pieces = []
    for day in range(8, 13):
        name = f"prediction_{recipe}_{day}.csv"
        if not store.ready(name):
            meta, x, _, _ = extended_day(store, day, ridge=ridge, e5=e5, attr=attr)
            preds, _ = predict_round(models, x, threads)
            store.save_table(name, meta[KEYS].assign(score=preds[recipe]))
            del x, meta, preds
        pieces.append(
            pd.read_csv(
                store.local / name, dtype={k: str for k in KEYS}, float_precision="round_trip"
            )
        )
    types = {k: "string" for k in KEYS}
    test = pd.read_csv(data / "test.csv.gz", usecols=KEYS, dtype=types)
    predictions_df = pd.concat(pieces, ignore_index=True).astype(types)
    aligned = packer.align_predictions(test, predictions_df)
    sample = data / "sample_submission.csv"
    if sample.exists():
        template = pd.read_csv(sample, usecols=KEYS, dtype=types)
        aligned = packer.align_predictions(template, aligned)
    packed = packer.pack_submission(aligned.copy())
    header, fingerprint, payload = packed.splitlines()
    positions = len(zlib.decompress(base64.b64decode(payload, validate=True)))
    expected = "e67d5baccf816b64fcfcd41adbb07da8ddbd851b570cc7ddff737dcf96ea066c"
    if (
        header != "BOOTCAMP-TOP10-1"
        or fingerprint != expected
        or positions != 287393
        or len(aligned) != 979632
    ):
        raise ValueError("Ответ не соответствует исходному тесту. Проверьте входные файлы.")
    store.save_table(csv_name, aligned)
    with store.output(txt_name) as path:
        path.write_text(packed, encoding="ascii")
    store.save_json(
        report,
        dict(
            model=recipe,
            rows=len(aligned),
            fingerprint=fingerprint,
            positions=positions,
            sha256=digest(store.local / txt_name),
        ),
    )
    return store.drive / txt_name
