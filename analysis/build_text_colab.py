"""Build the standalone second-round notebook, sharing baseline cells with v1."""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "avito_rank"
original = json.loads((ROOT / "notebooks" / "avito_four_methods.ipynb").read_text())
cells = []


def add(text, kind="markdown"):
    text = textwrap.dedent(text).strip() + "\n"
    cell = dict(
        cell_type=kind, id=f"text-{len(cells):02}", metadata={}, source=text.splitlines(True)
    )
    if kind == "code":
        compile(text, cell["id"], "exec")
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


def code(text):
    add(text, "code")


def shared(i):
    return "".join(original["cells"][i]["source"])


def extract(module, start, end=None):
    text = (SRC / f"{module}.py").read_text()
    i = text.index(start)
    return text[i : text.index(end, i) if end else None].strip()


add("""
# Семантика, свойства товара и выбор эксперта

Проверим, как на качество ранжирования влияют смысловая близость запроса и заголовка, свойства товара и выбор весов моделей. Для сравнения усредним прогнозы трёх моделей LightGBM с разными seed. В первом запуске одиночная модель получила 0,32348464 на 10 466 выдачах Stepik.

### Как запустить

1. В Colab выберите «Среда выполнения → Сменить среду выполнения → T4 GPU». Запустите все ячейки. Подтвердите доступ к Google Диску. Укажите ID исходной папки в FOLDER_ID или путь в DATA_DIR.
2. Ноутбук сам возьмёт готовые признаки и модели из `Мой диск/AvitoRanking/four_methods_v1/full`. Если они недоступны, недостающие этапы будут рассчитаны заново в другой папке. ZIP и первый ноутбук не нужны.
3. После сбоя запустите все ячейки с прежними настройками. Прогресс хранится в `Мой диск/AvitoRanking/text_v2/full`. Незавершённое обучение одной модели либо одна часть косинусов E5 пересчитается. Одновременно запускайте только одну сессию в этой папке.

С готовым кешем на проверку стоит отвести от 40 до 100 минут. Если модель пройдёт отбор, обучение на всех данных и прогноз для теста могут занять ещё от 20 до 60 минут. Оставьте около 3 ГБ на Google Диске и 6 ГБ локально.
""")
add("## 1. Настройки")
code("""
FOLDER_ID = ""  # @param {type:"string"}
DATA_DIR = ""  # @param {type:"string"}
RUN_NAME = "text_v2"  # @param {type:"string"}
BATCH_SIZE = 256  # @param [64, 128, 256, 512] {type:"raw"}
THREADS = 2  # @param {type:"integer"}
QUICK = False  # @param {type:"boolean"}
FINAL = "auto"  # @param ["auto", "off", "base", "e5", "product", "joint", "adaptive", "hybrid"]
""")
add("""
**По умолчанию** проверяем весь train. `QUICK=True` предназначен для технической проверки на 5% выдач, без упаковки. `FINAL="off"` отключает сборку файла, `auto` готовит кандидата только при устойчивом приросте. Другие значения позволяют выбрать конкретную модель. Если изменили код признаков или параметры моделей, задайте новое имя запуска. Для смены FINAL новое имя не нужно.
""")
code(
    shared(4).replace(
        '"rapidfuzz==3.14.3"',
        '"rapidfuzz==3.14.3",\n                "transformers>=4.48,<6", "sentencepiece", "safetensors"',
    )
)
code(
    shared(5)
    + """
if RUN_NAME == "four_methods_v1" or BATCH_SIZE not in (64, 128, 256, 512):
    raise ValueError("Проверьте RUN_NAME и BATCH_SIZE.")
"""
)
add("""
## 2. Данные и контрольные точки

Сверяем SHA-256 копий. Старые файлы подключаем только для чтения. Для запросов к общей папке Drive иногда нужна вторая авторизация. В качестве альтернативы укажите в `DATA_DIR` папку с тремя исходными файлами, например `/content/drive/MyDrive/Avito/data`.
""")
code(shared(7))
code(shared(8))
code(extract("text_round", "MODEL_ID =", "class E5Encoder"))
code("""
mode = "quick" if QUICK else "full"
root = Path("/content/drive/MyDrive/AvitoRanking")
run = root / RUN_NAME / mode
local = Path("/content/avito_cache") / RUN_NAME / mode
store = TextStore(run, local, root / "four_methods_v1" / mode)
if not (FOLDER_ID or DATA_DIR):
    raise ValueError("Укажите FOLDER_ID или DATA_DIR.")
store.log.info("Папка запуска (%s)", run)
store.log.info("Исходный кеш, %s, доступен %s", store.previous, store.previous.exists())
store.log.info("LightGBM %s, pandas %s, numpy %s", lgb.__version__, pd.__version__, np.__version__)
data = copy_inputs(Path("/content/avito_inputs"), FOLDER_ID, DATA_DIR, store.log)
""")
add("""
## 3. Контроль и повторное использование признаков

В NDCG@10 используем веса 0, 1 и 3. Усредняем оценки по выдачам с действием. При равных прогнозах сортируем по возрастанию строкового `item_id`. Для сверки с первым запуском используем модель с seed 73. Новые варианты сравниваем со средним прогнозом моделей с seed 73, 42 и 137.

Функции прошлой серии описаны здесь для автономного запуска. Если контрольные суммы совпадают, расчёт этих признаков пропускается. Ridge нужен адаптивной смеси. Affine и отбор сложных примеров в эту серию не входят.
""")
for index in (11, 12, 13, 14, 16, 17, 18, 20, 26):
    code(shared(index))
code(extract("challengers", "def mix_experts"))
# The shared preparation helpers have an optional affine branch. Keep it defined.
code(shared(22))
code(shared(27))
code(shared(28))
code("""
prepare_split(store, data, quick=QUICK, use_affine=False)
store.log.info("Контрольные признаки train готовы")
""")

add("""
## 4. Товарные признаки

Для поиска «айфон 13 256 ГБ» сравниваем марку, модель и объём памяти. Разделяем отсутствие информации и явный конфликт. Отдельно отмечаем слова «для», «без», признаки аксессуаров и ремонта. Объявление с совпадающими цифрами может оказаться чехлом.

Словари ограничены частыми семействами и марками. Отдельные признаки могут ошибаться. Ранкер учится, когда им доверять. Мы не исключаем кандидатов по этим правилам.
""")
code(extract("products", "ALIASES =", "def product_match"))
code(extract("products", "def product_match"))
code("""
examples = pd.DataFrame({
    "search_id": ["demo"] * 3, "query": ["айфон 13 256 гб"] * 3,
    "title": ["Apple iPhone 13 256GB", "iPhone 13 128 ГБ", "Чехол для iPhone 13"],
})
show = ["attr_brand_match", "attr_code_match", "attr_size_conflict", "attr_accessory_extra"]
display(pd.concat([examples.title, product_features(examples)[show]], axis=1))
""")
add("""
## 5. Многоязычная E5-small

Используется `intfloat/multilingual-e5-small` с зафиксированной версией весов. На вход подаются строки с разными префиксами для запроса и объявления. Модель работает локально в Colab, тексты не передаются в API. Дообучение не требуется.

Считаем косинусы блоками до 32 768 пар. Внутри блока одинаковые строки кодируются один раз. Векторы удаляем, на Drive сохраняем числа. После сборки дня получаем ранги, отставание от лидера и расхождение с pCTR и лексическими признаками. Ускоритель нужен только для недостающих блоков E5.
""")
code(extract("text_round", "class E5Encoder", "def prepare_text"))
code(extract("text_round", "def prepare_text"))
code("""
prepare_text(store, data, True, batch_size=BATCH_SIZE)
store.log.info("Признаки E5 и товаров готовы")
""")
add("""
## 6. Какие модели сравниваем

| Вариант | Признаки и правило |
|---|---|
| base | Контроль, усреднение трёх ранкеров |
| e5 | Контроль + 9 семантических признаков |
| product | Контроль + 25 товарных признаков |
| joint | Оба текстовых блока вместе |
| adaptive | При доле повторов выше 15% подключаем Ridge, в выдачах длиннее 35 кандидатов подключаем смесь экспертов |
| hybrid | Среднее joint и adaptive |

У первых четырёх вариантов по три seed. В adaptive половина веса остаётся у контроля, вторая половина делится поровну между применимыми экспертами прошлого запуска. При отсутствии подходящей группы сохраняется контроль. Пороги выбраны по предыдущему анализу на этих же днях. Проверка гипотезы о пользе адаптации исследовательская.
""")
code(
    extract("trials", "PARAMS =", "# Компоненты")
    + "\n"
    + extract("text_trials", "SEEDS =", "def conditional_score")
)
code(extract("text_trials", "def conditional_score", "def evaluate_round"))
add("""
## 7. Валидация и выбор

Для проверки на дне 2 обучаем модель на данных дня 0. Для проверки на дне 3 добавляем день 1, а для проверки на дне 4 добавляем и день 2. Так между обучением и проверкой всегда остаются сутки для учёта действий. В режиме `full` считаем повторы за весь день. В режиме `sparse` делим выдачи на группы и считаем повторы внутри каждой группы, чтобы приблизить их долю к тестовой.

Выбираем модель по дням 2 и 3. Оценка в режиме `sparse` получает вес 70%, в режиме `full` 30%. День 4 уже использовали для анализа ошибок, поэтому он служит повторной проверкой. Интервалы в `metrics.csv` рассчитаны парным bootstrap по выдачам. Один товар может встречаться в нескольких выдачах, и этот метод не полностью учитывает такую зависимость.
""")
code(extract("text_trials", "def evaluate_round", "def choose_text_method"))
code(extract("text_trials", "def choose_text_method", "def make_answer"))
code("""
summary, metrics, stability, winner = run_comparison(store, THREADS)
print("По дням 2 и 3 выбран", winner)
display(summary.round(6))
display(stability.round(6))
display(metrics.loc[(metrics.day == 4) & metrics["view"].eq("sparse")].round(6))
if QUICK:
    print("Технический прогон. Не используйте оценки для выбора модели.")
""")
code("""
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sparse_results = metrics[metrics["view"] == "sparse"]
diff = sparse_results.pivot(index="model", columns="day", values="delta").reindex(METHODS[1:])
diff.plot.barh(ax=axes[0], color=["#a6c8c0", "#31897c", "#255173"], width=0.76)
axes[0].axvline(0, color="#253540", linewidth=1)
axes[0].set(title="Прирост к среднему трёх моделей", xlabel="Δ NDCG@10", ylabel="")
axes[0].legend(title="День")
control = stability.xs("sparse", level="view")
control[["seed_73", "seed_42", "seed_137", "ensemble"]].plot(
    ax=axes[1], style=["o--", "s--", "d--", "o-"], color=["#7997ad", "#bd8869", "#827ab0", "#006550"])
axes[1].set(title="Контроль при редких повторах", xlabel="День", ylabel="NDCG@10", xticks=[2, 3, 4])
for ax in axes:
    ax.grid(alpha=0.2)
plt.tight_layout()
with store.output("comparison.png") as path:
    plt.savefig(path, format="png", dpi=150, bbox_inches="tight")
plt.show()
""")
add("""
## 8. Сборка файла

В режиме `auto` новый ответ готовим, если победитель отличается от base, улучшает sparse минимум в двух днях из трёх, средний прирост по дням не менее 0,002 и на дне 4 изменение положительно. Это ориентир для экономии попыток. Для конкретного метода можно выбрать имя в FINAL и повторно выполнить ячейки.

Финальный ранкер обучается на всех пяти днях. Для test сохраняется каждый завершённый день. Упаковщик организаторов проверяет состав пар и формат. Файл остаётся на Диске.
""")
code(shared(38))
code(extract("text_trials", "def make_answer"))
code("""
candidate = winner if FINAL == "auto" else FINAL
if QUICK or FINAL == "off":
    print("Финальное обучение отключено.")
elif FINAL == "auto" and not confirmed(summary, winner):
    print("Критерий устойчивого улучшения не выполнен. Новый ответ не собирался.")
else:
    answer = make_answer(store, data, candidate, packer, THREADS, BATCH_SIZE)
    print("Кандидат для ручной проверки", answer)
print("Отчёты", run)
print("Отчёты сохранены в summary.csv, metrics.csv, stability.csv и seeds.csv.")
""")
add("""
### Как прочитать результаты

- В `summary.csv` собраны результаты отбора и проверки на дне 4. Поле `sparse_gain` показывает средний прирост за три дня при редких повторах, а `wins` считает дни с положительным приростом.
- В `metrics.csv` для каждой из 36 оценок приведена разница с ансамблем `base` (`delta`) и с одиночной моделью первого запуска (`vs_base73`).
- В `stability.csv` можно сравнить три базовые модели и их ансамбль. Если доступен предыдущий отчёт, `replay_delta` показывает, насколько изменилась оценка при seed 73. В `seeds.csv` записаны результаты отдельных моделей.
- График сохраняется в `comparison.png`, ход расчёта записывается в `run.log`. После сборки появится файл `submission-top10_*.txt` для ручной проверки.
""")
name = "avito_text_v2.ipynb"
doc = dict(
    cells=cells,
    nbformat=4,
    nbformat_minor=5,
    metadata={
        "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
        "colab": {"name": name, "provenance": [], "gpuType": "T4"},
        "accelerator": "GPU",
    },
)
(ROOT / "notebooks" / name).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
