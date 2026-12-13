# %% Контекст выдачи
import torch
from torch import nn

torch.set_num_threads(THREADS)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 7
VARIANTS = ("actions", "sessions", "leaders", "sets")
store.log.info("DeepSets на %s", DEVICE)


def linked_searches(frame, pool):
    """Связываем выдачи через предыдущий показ товара. Время оценено по возрасту."""
    z = pd.DataFrame(
        dict(
            group=pd.factorize(frame.search_id)[0],
            item=pd.factorize(frame.item_id)[0],
            pool=pool,
            age=frame.item_age_days * 24,
            score=2 * prior(frame),
        )
    )
    ordered = z.sort_values(["pool", "item", "age"])
    prev = ordered.groupby(["pool", "item"], sort=False)[["group", "age", "score"]].shift()
    delay = ordered.age - prev.age
    valid = delay.gt(0) & delay.le(24)
    pairs = pd.DataFrame(
        dict(
            current=ordered.group, previous=prev.group, gap=delay, change=ordered.score - prev.score
        )
    ).loc[valid]
    groups = pairs.groupby(["current", "previous"], sort=False)
    support = groups.change.transform("size") - 1
    shift = (groups.change.transform("sum") - pairs.change) / support.replace(0, np.nan)
    residual = pairs.change - shift
    spread = groups.gap.transform("max") - groups.gap.transform("min")
    reliable = support.ge(2) & spread.le(0.1)
    result = pd.DataFrame(
        dict(
            link_count=support,
            link_hours=pairs.gap,
            link_delta=pairs.change,
            link_shift=shift,
            link_residual=residual,
            link_spread=spread,
            link_trusted=residual.where(reliable),
        )
    ).reindex(frame.index)
    result["link_share"] = result.link_trusted.notna().groupby(z.group).transform("mean")
    return result.astype("float32")


def leader_features(frame):
    """Первый этап сортирует по pCTR. Для самого лидера используем других соседей."""
    group = frame.search_id
    pos = frame.pctr.fillna(-1).groupby(group, sort=False).rank(method="first", ascending=False)
    in_top = pos.le(3)
    result = {}
    for key in ("price", "item_age_days", "pctr"):
        value = np.log1p(frame[key].clip(lower=0)) if key != "pctr" else frame[key]
        leader = value.where(in_top)
        count = leader.groupby(group).transform("count") - leader.notna().astype(int)
        total = leader.groupby(group).transform("sum") - leader.fillna(0)
        result["lead_" + key] = value - total / count.replace(0, np.nan)
    titles = frame.title.fillna("").str.lower()
    first = titles.where(pos.eq(1)).groupby(group).transform("first")
    second = titles.where(pos.eq(2)).groupby(group).transform("first")
    peer = first.where(pos.ne(1), second).fillna("")
    result["lead_similarity"] = [fuzz.token_set_ratio(a, b) / 100 for a, b in zip(titles, peer)]
    return pd.DataFrame(result, dtype="float32")


def action_features(frame):
    x = frame[
        ["price", "pctr", "item_age_days"]
        + [k for k in frame if k.startswith("user_") or k.startswith("price_vs_")]
    ].copy()
    group = frame.search_id
    x["size"] = group.groupby(group).transform("size")
    for col in ("pctr", "price", "item_age_days"):
        values = x[col].groupby(group, sort=False)
        x[col + "_rank"] = values.rank(pct=True)
        x[col + "_gap"] = x[col] - values.transform("max")
    x["match"] = [
        fuzz.token_set_ratio(q.lower(), t.lower()) for q, t in zip(frame["query"], frame.title)
    ]
    x["title_len"] = frame.title.str.len()
    return x.astype("float32")


def extra_day(frame, day, coverage):
    base = store.local / f"d{day}_base.npz"
    with np.load(base) as b:
        wanted = pd.MultiIndex.from_arrays([b[k] for k in KEYS])
    take = pd.MultiIndex.from_frame(frame[KEYS]).get_indexer(wanted)
    if (take < 0).any():
        raise ValueError(f"День {day}, несовместимые ключи")

    def actions():
        block = feature_array(action_features(frame), slice(None))
        block["take"] = take
        if "target" in frame:
            block["label"] = (frame.target.to_numpy() > 0).astype("int8")
        return block

    store.arrays(f"all_{day}.npz", actions)
    store.arrays(
        f"leaders_{day}.npz", lambda: feature_array(leader_features(frame).iloc[take], slice(None))
    )
    for view in ["full", "sparse"] if day in (2, 3, 4) else ["full"]:

        def links(view=view):
            pool = partition_searches(frame, coverage, 42) if view == "sparse" else 0
            return feature_array(linked_searches(frame, pool).iloc[take], slice(None))

        store.arrays(f"links_{day}_{view}.npz", links)


def prepare_extra(train):
    days = range(5) if train else range(8, 13)
    pending = []
    for day in days:
        files = [f"all_{day}", f"leaders_{day}", f"links_{day}_full"]
        if day in (2, 3, 4):
            files.append(f"links_{day}_sparse")
        if not all(store.ready(k + ".npz") for k in files):
            pending.append(day)
    if pending:
        test = pd.read_csv(data / "test.csv.gz", usecols=["item_id", "day"], dtype={"item_id": str})
        coverage = test.duplicated(keep=False).mean()
        del test
        raw = read_candidates(data / ("train.csv.gz" if train else "test.csv.gz"), labeled=train)
        for day in pending:
            store.log.info("Дополнительные признаки, день %d", day)
            extra_day(raw.loc[raw.day.eq(day)].reset_index(drop=True), day, coverage)
            gc.collect()


# %% Нейросеть по целым выдачам
class SearchSet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(width, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(144, 48), nn.SiLU(), nn.Dropout(0.1), nn.Linear(48, 1))

    def forward(self, x, group, counts):
        """Сопоставляем представление товара со средним по его выдаче."""
        h = self.encode(x)
        sums = h.new_zeros((len(counts), h.shape[1])).index_add_(0, group, h)
        center = (sums / counts[:, None])[group]
        return self.head(torch.cat([h, center, h - center], dim=1)).flatten()


def set_batches(meta, epoch=None):
    sizes = group_sizes(meta.search_id)
    ends = sizes.cumsum()
    order = np.arange(len(sizes))
    if epoch is not None:
        np.random.default_rng(907 + epoch).shuffle(order)
    # Граница батча всегда проходит между выдачами.
    for start in range(0, len(order), 96):
        ids = order[start : start + 96]
        n = sizes[ids].astype("int64")
        g = np.repeat(np.arange(len(n)), n)
        rows = (ends[ids] - n)[g] + np.arange(len(g)) - (n.cumsum() - n)[g]
        yield tuple(torch.as_tensor(a, device=DEVICE) for a in (rows, g, n))


def tensor_features(frame, stats=None):
    if stats is not None:
        frame = frame[stats["columns"]]
    values = frame.to_numpy(dtype=np.float32, copy=True)
    np.nan_to_num(values, copy=False, posinf=0, neginf=0)
    np.clip(values, -1e7, 1e7, out=values)
    x = torch.from_numpy(values)
    if stats is None:
        stats = dict(
            columns=list(frame), mean=x.mean(0), scale=x.std(0, unbiased=False).clamp_min(0.0001)
        )
    return x.sub_(stats["mean"]).div_(stats["scale"]).clamp_(-6, 6).to(DEVICE), stats


def set_model(stage, meta=None, frame=None):
    name = stage + "_sets.pt"
    torch.manual_seed(907)
    state = (
        torch.load(store.local / name, map_location="cpu", weights_only=True)
        if store.ready(name)
        else None
    )
    if state is None or state["epoch"] < EPOCHS:
        x, stats = tensor_features(frame)
        target = torch.tensor(NDCG(meta).normalized_targets(), device=DEVICE, dtype=torch.float32)
        offset = torch.tensor(prior(frame), device=DEVICE, dtype=torch.float32)
    else:
        stats = state["stats"]
    model = SearchSet(len(stats["columns"])).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    for epoch in range(state["epoch"] if state else 0, EPOCHS):
        torch.manual_seed(907 + epoch)
        losses = []
        for rows, group, n in set_batches(meta, epoch):
            score = offset[rows] + model(x[rows], group, n)
            peak = torch.segment_reduce(score.detach(), "max", lengths=n)
            centered = score - peak[group]
            total = torch.segment_reduce(centered.exp(), "sum", lengths=n)
            loss = -(target[rows] * (centered - total.log()[group])).sum() / len(n)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        with store.output(name) as path:
            torch.save(
                dict(
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    stats=stats,
                    epoch=epoch + 1,
                ),
                path,
            )
        store.log.info(
            "%s, DeepSets %d/%d, loss %.5f",
            stage,
            epoch + 1,
            EPOCHS,
            torch.stack(losses).mean().item(),
        )
    return model.eval(), stats


@torch.no_grad()
def set_scores(pair, meta, x):
    model, stats = pair
    features, _ = tensor_features(x, stats)
    pieces = [model(features[rows], group, n).cpu().numpy() for rows, group, n in set_batches(meta)]
    return prior(x) + np.concatenate(pieces)


# %% Обучение и прогноз
def augmented(day, view="full"):
    meta, x, _, _ = extended_day(store, day, sparse=view == "sparse")
    links = read_block(store.local / f"links_{day}_{view}.npz")
    leaders = read_block(store.local / f"leaders_{day}.npz")
    if len(meta) != len(links) or len(meta) != len(leaders):
        raise ValueError("Размеры дневных таблиц различаются")
    return meta, pd.concat([x, links, leaders], axis=1)


def classifier(days):
    blocks, labels = [], []
    for day in days:
        path = store.local / f"all_{day}.npz"
        blocks.append(read_block(path))
        with np.load(path) as b:
            labels.append(b["label"])
    store.log.info("Классификатор, %d показов, включая выдачи без действий", sum(map(len, labels)))
    dataset = lgb.Dataset(pd.concat(blocks, ignore_index=True), label=np.concatenate(labels))
    del blocks
    return lgb.train(
        dict(
            PARAMS,
            objective="binary",
            verbosity=-1,
            max_bin=127,
            num_threads=THREADS,
            force_col_wise=True,
        ),
        dataset,
        num_boost_round=110,
    )


def fit_candidates(stage, days):
    models = {"hybrid": fit_round(store, stage, days, "hybrid", THREADS)}
    name = stage + "_actions.txt"
    if not store.ready(name):
        with store.output(name) as path:
            classifier(days).save_model(str(path))
    models["actions"] = lgb.Booster(model_file=str(store.local / name))
    frames = None
    for method in ("sessions", "leaders", "sets"):
        name = f"{stage}_{method}.txt"
        if method != "sets" and store.ready(name):
            models[method] = lgb.Booster(model_file=str(store.local / name))
            continue
        if method == "sets" and store.ready(stage + "_sets.pt"):
            state = torch.load(
                store.local / (stage + "_sets.pt"), map_location="cpu", weights_only=True
            )
            if state["epoch"] == EPOCHS:
                models[method] = set_model(stage)
                continue
        if frames is None:
            batches = [augmented(d) for d in days]
            meta, frames = [pd.concat(parts, ignore_index=True) for parts in zip(*batches)]
            del batches
        if method == "sets":
            models[method] = set_model(stage, meta, frames)
        else:
            skip = "lead_" if method == "sessions" else "link_"
            cols = [k for k in frames if not k.startswith(skip)]
            with store.output(name) as path:
                models[method] = train_ranker(meta, frames[cols], PARAMS, TREES, THREADS)
                models[method].save_model(str(path))
    return models


def predict_candidates(models, day, view):
    meta, x = augmented(day, view)
    ref = predict_round(models["hybrid"], x, THREADS)[0]["hybrid"]
    path = store.local / f"all_{day}.npz"
    with np.load(path) as b:
        subset = read_block(path).iloc[b["take"]]
    raw = {
        "actions": models["actions"].predict(subset, raw_score=True, num_threads=THREADS),
        "sets": set_scores(models["sets"], meta, x),
    }
    for method in ("sessions", "leaders"):
        model = models[method]
        raw[method] = prior(x) + model.predict(
            x[model.feature_name()], raw_score=True, num_threads=THREADS
        )

    def standardize_by_search(values):
        v = pd.Series(values)
        g = v.groupby(meta.search_id, sort=False)
        return ((v - g.transform("mean")) / g.transform("std", ddof=0).clip(lower=0.001)).to_numpy()

    # Выравниваем масштаб прогнозов до смешивания внутри каждой выдачи.
    base = standardize_by_search(ref)
    scores = {"hybrid": ref}
    for key, values in raw.items():
        scores[key] = 0.7 * base + 0.3 * standardize_by_search(values)
    scores["mix"] = np.mean([scores[k] for k in VARIANTS], axis=0)
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Некорректный прогноз")
    return meta, scores, raw


# %% Сравнение на трёх днях
def validation_day(day):
    pending = [v for v in ("full", "sparse") if not store.ready(f"eval_{day}_{v}.csv")]
    if pending:
        models = fit_candidates(f"day{day}", range(day - 1))
        for view in pending:
            meta, scores, raw = predict_candidates(models, day, view)
            metric = NDCG(meta)
            control = metric.per_search(scores["hybrid"])
            rows = []
            for key, score in scores.items():
                values = metric.per_search(score)
                delta = values - control
                lo, hi = paired_interval(delta)
                rows.append(
                    dict(
                        day=day,
                        view=view,
                        method=key,
                        ndcg=values.mean(),
                        delta=delta.mean(),
                        low=lo,
                        high=hi,
                        misses=int((values == 0).sum()),
                        standalone=metric.mean(raw[key]) if key in raw else np.nan,
                    )
                )
                store.log.info(
                    "День %d, %s, %s %.6f (%+.6f)", day, view, key, values.mean(), delta.mean()
                )
            store.save_table(f"eval_{day}_{view}.csv", pd.DataFrame(rows))
    return pd.concat([pd.read_csv(store.local / f"eval_{day}_{v}.csv") for v in ("full", "sparse")])


def decide(metrics):
    """Выбираем модель на днях 2 и 3. День 4 может только отменить сборку."""
    table = metrics.pivot(index="method", columns=["view", "day"], values="delta")
    dev = table.loc[:, table.columns.get_level_values("day") < 4]
    selection = 0.7 * dev["sparse"].mean(axis=1) + 0.3 * dev["full"].mean(axis=1)
    result = pd.DataFrame(
        dict(
            selection=selection,
            sparse_gain=table["sparse"].mean(axis=1),
            wins=(table["sparse"] > 0).sum(axis=1),
            check_sparse=table["sparse"][4],
            check_full=table["full"][4],
        )
    )
    result = result.sort_values("selection", ascending=False)
    winner = result.index[0]
    row = result.loc[winner]
    ok = bool(
        row.selection > 0 and row.check_sparse > 0 and row.sparse_gain >= 0.001 and row.wins >= 2
    )
    store.save_table("metrics.csv", metrics)
    store.save_table("summary.csv", result.reset_index())
    store.save_json("decision.json", dict(winner=winner, recommended=ok))
    return result, winner, ok
