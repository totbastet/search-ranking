"""Paired temporal comparisons and the final candidate."""

import base64
import gc
import zlib

import lightgbm as lgb
import numpy as np
import pandas as pd

from .challengers import mining_mask, mix_experts
from .checkpoints import digest
from .data import KEYS
from .listwise import prior, train_ranker
from .metric import NDCG
from .prepare_trials import load_day, prepare_split
from .report import paired_interval

PARAMS = dict(
    num_leaves=45,
    min_data_in_leaf=150,
    learning_rate=0.08,
    lambda_l2=5.0,
    feature_fraction=0.85,
    seed=73,
)
TREES = 80
# Компоненты, необходимые для каждого варианта. Общие модели обучаем один раз.
RECIPES = {
    "base": ["base"],
    "ridge": ["ridge"],
    "affine": ["affine"],
    "moe": ["base", "cold"],
    "hard": ["base", "mined"],
    "ridge_affine": ["ridge_affine"],
    "all": ["ridge_affine", "cold_ridge", "mined_both"],
}


def training_data(store, days):
    batches = [load_day(store, d) for d in days]
    meta = pd.concat([batch[0] for batch in batches], ignore_index=True)
    table = pd.concat([batch[1] for batch in batches], ignore_index=True)
    fixed, base = batches[0][2:]
    ridge = [col for col in table if col.startswith(("typical_", "unexpected_"))]
    affine = [col for col in table if col.startswith("affine_")]
    columns = {
        "base": base,
        "mined": base,
        "cold": fixed,
        "ridge": base + ridge,
        "cold_ridge": fixed + ridge,
        "affine": base + affine,
        "ridge_affine": base + ridge + affine,
        "mined_both": base + ridge + affine,
    }
    return meta, table, columns


def fit_components(store, stage, days, recipes, threads):
    names = list(dict.fromkeys(m for recipe in recipes for m in RECIPES[recipe]))
    paths = {m: f"{stage}_{m}.txt" for m in names}
    missing = [m for m in names if not store.ready(paths[m])]
    if missing:
        store.log.info("%s, обучение на днях %s, осталось моделей %d", stage, days, len(missing))
        meta, features, columns = training_data(store, days)
        hard = mining_mask(meta, features)
        for name in missing:
            with store.output(paths[name]) as path:
                mask = hard if name.startswith("mined") else slice(None)
                x = features.loc[mask, columns[name]].reset_index(drop=True)
                labels = meta.loc[mask].reset_index(drop=True)
                store.log.info("%s, %d строк, %d признаков", name, len(x), x.shape[1])

                def progress(env):
                    if (env.iteration + 1) % 20 == 0:
                        store.log.info("%s, %d/%d деревьев", name, env.iteration + 1, TREES)

                ranker = train_ranker(labels, x, PARAMS, TREES, threads, callbacks=[progress])
                ranker.save_model(str(path))
                del x, labels, ranker
            gc.collect()
    else:
        store.log.info("%s, все модели уже сохранены", stage)
    return {m: lgb.Booster(model_file=str(store.local / paths[m])) for m in names}


def predictions(models, features, recipes, threads):
    raw = {}
    for name, model in models.items():
        x = features[model.feature_name()]
        raw[name] = prior(x) + model.predict(x, raw_score=True, num_threads=threads)
    share = features.search_repeated_item_share.to_numpy()
    scores = {}
    for name in recipes:
        if name == "moe":
            scores[name] = mix_experts(raw["base"], raw["cold"], share)
        elif name == "hard":
            scores[name] = 0.65 * raw["base"] + 0.35 * raw["mined"]
        elif name == "all":
            warm = 0.65 * raw["ridge_affine"] + 0.35 * raw["mined_both"]
            scores[name] = mix_experts(warm, raw["cold_ridge"], share)
        else:
            scores[name] = raw[name]
        if not np.isfinite(scores[name]).all():
            raise ValueError(f"Некорректный прогноз {name}")
    return scores


def score_day(store, day, view, models, threads):
    meta, features, _, _ = load_day(store, day, sparse=view == "sparse")
    scores = predictions(models, features, RECIPES, threads)
    metric = NDCG(meta)
    baseline = metric.per_search(scores["base"])
    groups = pd.DataFrame({"search_id": metric.searches})
    rows = []
    for name, values in scores.items():
        ndcg = metric.per_search(values)
        groups[name] = ndcg
        delta = ndcg - baseline
        lower, upper = paired_interval(delta)
        rows.append(
            dict(
                day=day,
                view=view,
                model=name,
                ndcg=ndcg.mean(),
                delta=delta.mean(),
                ci_low=lower,
                ci_high=upper,
                queries=len(ndcg),
                misses=int((ndcg == 0).sum()),
            )
        )
        store.log.info(
            "День %d, %-6s, %-13s NDCG %.6f (%+.6f)", day, view, name, ndcg.mean(), delta.mean()
        )
    store.save_table(f"day{day}_{view}_queries.csv", groups)
    store.save_table(f"day{day}_{view}.csv", pd.DataFrame(rows))


def validate_day(store, day, threads):
    pending = []
    for view in ("full", "sparse"):
        if not (
            store.ready(f"day{day}_{view}.csv") and store.ready(f"day{day}_{view}_queries.csv")
        ):
            pending.append(view)
    if pending:
        models = fit_components(store, f"day{day}", list(range(day - 1)), RECIPES, threads)
        for view in pending:
            score_day(store, day, view, models, threads)
    else:
        store.log.info("День %d, валидация уже готова", day)
    return pd.concat(
        [pd.read_csv(store.local / f"day{day}_{v}.csv") for v in ("full", "sparse")],
        ignore_index=True,
    )


def choose_candidate(development):
    # Не подбираем веса по последнему дню. При равенстве оставляем базовую модель.
    if set(development.day) != {2, 3}:
        raise ValueError("Для выбора используем только дни 2 и 3.")
    table = development.groupby(["model", "view"]).ndcg.mean().unstack()
    table["selection"] = 0.7 * table["sparse"] + 0.3 * table["full"]
    table = table.reindex(RECIPES).sort_values("selection", ascending=False, kind="stable")
    return table, table.index[0]


def validate(store, threads=2):
    dev = pd.concat([validate_day(store, day, threads) for day in (2, 3)], ignore_index=True)
    ranking, winner = choose_candidate(dev)
    store.save_table("development.csv", ranking.reset_index())
    store.save_json("selection.json", dict(model=winner, days=[2, 3], sparse_weight=0.7))
    store.log.info("Выбор по дням 2 и 3 зафиксирован (%s)", winner)
    check = validate_day(store, 4, threads)
    scores = pd.concat([dev, check], ignore_index=True)
    store.save_table("metrics.csv", scores)
    summary = ranking.join(
        check.pivot(index="model", columns="view", values="ndcg").add_prefix("day4_")
    )
    summary["day4_delta"] = summary.day4_sparse - summary.loc["base", "day4_sparse"]
    summary["selected"] = summary.index == winner
    store.save_table("summary.csv", summary.reset_index())
    return summary, scores, winner


def build_candidate(store, data, recipe, packer, threads=2):
    if recipe not in RECIPES:
        raise ValueError(f"Выберите модель из {list(RECIPES)}")
    use_ridge = recipe in ("ridge", "ridge_affine", "all")
    use_affine = recipe in ("affine", "ridge_affine", "all")
    csv_name, txt_name = f"submission_{recipe}.csv", f"submission-top10_{recipe}.txt"
    report = f"check_{recipe}.json"
    if all(store.ready(name) for name in (report, csv_name, txt_name)):
        store.log.info("Готовый файл уже есть (%s)", store.drive / txt_name)
        return store.drive / txt_name

    prepare_split(store, data, train=False, use_ridge=use_ridge, use_affine=use_affine)
    models = fit_components(store, "final", list(range(5)), [recipe], threads)
    pieces = []
    for day in range(8, 13):
        name = f"prediction_{recipe}_{day}.csv"
        if not store.ready(name):
            meta, x, _, _ = load_day(store, day, ridge=use_ridge, affine=use_affine)
            pred = predictions(models, x, [recipe], threads)[recipe]
            store.save_table(name, meta[KEYS].assign(score=pred))
            del x, pred, meta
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
