"""Assemble the standalone last round from tested shared Colab cells."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
nb = json.loads((root / "notebooks" / "avito_text_v2.ipynb").read_text())
old = ["".join(c["source"]) for c in nb["cells"]]
cells = []


def add(text, kind="code"):
    cell = dict(
        id=f"final-{len(cells):02}",
        cell_type=kind,
        metadata={},
        source=(text.strip() + "\n").splitlines(True),
    )
    if kind == "code":
        compile(text.strip(), cell["id"], "exec")
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


def md(text):
    add(text, "markdown")


md("""# Финальное сравнение с Hybrid

**Сравниваем четыре модели с Hybrid.** На Stepik он получил 0,32513651. В Colab выберите ускоритель T4, заполните `FOLDER_ID` или `DATA_DIR`, нажмите «Выполнить все» и разрешите доступ к Диску.

Ноутбук ищет готовые признаки и модели в `text_v2/full` и `four_methods_v1/full`. Если каких-то файлов нет, он рассчитает их заново. Новые результаты сохраняются в `AvitoRanking/final_v3/full`. Если связь прервётся, повторите запуск с теми же настройками. DeepSets продолжит обучение с последней сохранённой эпохи. Не запускайте две копии одновременно.

`FINAL="auto"` собирает один файл после успешной проверки. `off` оставляет только отчёты. Выбор конкретного метода позволяет собрать файл вручную. Отправка на Stepik выполняется самостоятельно.""")
add(
    old[2].split("QUICK =")[0].replace("text_v2", "final_v3")
    + """QUICK = False
FINAL = "auto"  # @param ["auto", "off", "actions", "sessions", "leaders", "sets", "mix"]
if RUN_NAME in ("text_v2","four_methods_v1"):
    raise ValueError("Выберите отдельную папку для финальной серии.")"""
)
md("## 1. Среда и проверка данных")
for i in [4, 5, 7, 8, 9]:
    add(old[i])
add(
    """class FinalStore(TextStore):
    def ready(self, name):
        if super().ready(name):
            return True
        # Используем контрольные суммы прошлой серии без записи в её каталог.
        if not name.startswith(("d", "attr_", "e5_", "cosine_", "final_")):
            return False
        previous = root / "text_v2" / "full"
        return self.restore(name, previous)

"""
    + old[10].replace("store = TextStore", "store = FinalStore")
)
md(
    "## 2. Признаки и контроль Hybrid\nГруппируем кандидатов по выдаче. Прежние признаки проверяем по SHA-256. Восстанавливаем отсутствующие блоки по дням."
)
for i in [12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 27, 28, 31, 32, 35, 36, 43]:
    add(old[i])
notes = [
    "Классификатор оценивает вероятность открытия карточки или контакта. При обучении учитываем и выдачи без действий. Чтобы найти связанные выдачи, сравниваем интервалы между показами одних и тех же товаров. Это косвенный признак, поскольку идентификаторов сессий в данных нет. Ещё в одном эксперименте сначала сортируем объявления по pCTR, а затем сравниваем каждый товар с лидерами выдачи.",
    "DeepSets кодирует кандидатов, считает среднее по каждой выдаче и уточняет логит по контексту. Обучаем семь эпох с групповой кросс-энтропией. Масштаб признаков определяем только по обучающим дням.",
    "Для каждой ветки сравниваем самостоятельную модель и смесь с Hybrid. После стандартизации внутри выдачи доля новой модели равна 30%. В mix эти 30% разделены поровну между четырьмя ветками.",
    "Между обучением и проверкой пропускаем сутки. Для отбора по дням 2 и 3 даём 70% веса режиму `sparse` и 30% режиму `full`. Если итоговый прирост положительный, проверяем выбранную модель на дне 4. В режиме `sparse` она должна обойти Hybrid на дне 4 и хотя бы ещё на одном дне. Для автоматической сборки средний прирост в этом режиме должен составить не менее 0,001 за три дня.",
]
parts = (root / "analysis/final_cells.py").read_text().split("# %% ")[1:]
for i, part in enumerate(parts):
    title, code = part.split("\n", 1)
    md(f"## {i + 3}. {title}\n\n" + notes[i])
    add(code)
add("""prepare_split(store, data, use_affine=False)
prepare_text(store, data, True, BATCH_SIZE)
prepare_extra(True)
metrics = pd.concat([validation_day(d) for d in (2,3,4)],ignore_index=True)
previous_metrics = root / "text_v2" / "full" / "metrics.csv"
if previous_metrics.is_file():
    old_metrics = pd.read_csv(previous_metrics)
    base_scores = old_metrics.loc[old_metrics.model.eq("hybrid"),["day","view","ndcg"]]
    replay = metrics.loc[metrics.method.eq("hybrid"),["day","view","ndcg"]].merge(
        base_scores, on=["day","view"], suffixes=("_now","_old"), validate="one_to_one")
    replay["difference"] = replay.ndcg_now - replay.ndcg_old
    store.save_table("replay.csv",replay)
    if replay.difference.abs().max() > .00001:
        store.log.warning("Контроль Hybrid изменился. Перед отправкой проверьте replay.csv.")
summary, winner, recommended = decide(metrics)
display(summary.round(6))
display(metrics[metrics["view"].eq("sparse")].round(6))
print("Выбран вариант", winner, "(прошёл проверку)" if recommended else "(не прошёл проверку)")""")
md(
    "## 7. Финальное обучение и упаковка\nПроверяем все пары и число позиций. В столбце `standalone` указана оценка отдельной модели, а в `ndcg` записан результат ансамбля. Ноутбук сохраняет отчёты в `summary.csv`, `metrics.csv` и `decision.json`, а ход расчёта пишет в `run.log`."
)
add(
    """def final_answer(recipe):
    csv_name, txt_name = f"submission_{recipe}.csv", f"submission-top10_{recipe}.txt"
    report = f"check_{recipe}.json"
    if all(store.ready(k) for k in (report,csv_name,txt_name)):
        return store.drive / txt_name
    prepare_split(store,data,train=False,use_affine=False)
    prepare_text(store,data,False,BATCH_SIZE)
    prepare_extra(False)
    models = fit_candidates("final",range(5))
    pieces = []
    for day in range(8,13):
        name = f"pred_{recipe}_{day}.csv"
        if not store.ready(name):
            meta, scores, individual = predict_candidates(models,day,"full")
            store.save_table(name,meta[KEYS].assign(score=scores[recipe]))
            del meta, scores, individual
        pieces.append(pd.read_csv(store.local/name,dtype={k:str for k in KEYS},float_precision="round_trip"))
    types = """
    + old[44].split("    types = ")[1]
)
add("""print("Папка отчётов", run)
if FINAL == "off" or (FINAL == "auto" and not recommended):
    print("Новый TXT не создавался. Сохраняем результат Hybrid.")
else:
    answer = final_answer(winner if FINAL == "auto" else FINAL)
    print("Файл для ручной проверки",answer)""")
nb["cells"] = cells
nb["metadata"]["colab"]["name"] = "avito_final_v3.ipynb"
(root / "notebooks" / "avito_final_v3.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
)
