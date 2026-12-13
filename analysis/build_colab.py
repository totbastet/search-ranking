"""Assemble a readable standalone notebook from the project's Python functions."""

import hashlib
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "avito_rank"
cells = []


def section(text, kind="markdown"):
    text = textwrap.dedent(text).strip() + "\n"
    cell = dict(
        cell_type=kind, id=f"step-{len(cells):02}", metadata={}, source=text.splitlines(True)
    )
    if kind == "code":
        compile(text, cell["id"], "exec")
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


def code(text):
    section(text, "code")


def excerpt(module, start, end=None):
    text = (SRC / f"{module}.py").read_text()
    i = text.index(start)
    return text[i : text.index(end, i) if end else None].strip()


section("""
# Четыре эксперимента с ранжированием

Сравним четыре способа улучшить ранжирование и проверим две комбинации. Базовая модель получила 0,32348464 на Stepik. Для запуска достаточно этого ноутбука.

**Первый запуск.** Выберите CPU в Colab. Укажите ID папки с тремя CSV в FOLDER_ID или путь в DATA_DIR. Нажмите «Выполнить все» и разрешите доступ к Google Диску. Для общей папки может потребоваться повторная авторизация. Оставьте 3 ГБ на Диске и 6 ГБ локально. На CPU расчёт займёт ориентировочно от 45 до 120 минут.

**Если сессия прервалась**, снова выполните все ячейки с прежними настройками. Ноутбук пропустит готовые этапы и повторит незавершённый. Используйте отдельное имя `RUN_NAME` для параллельного запуска или при изменении признаков и параметров модели.

Ноутбук ничего не публикует и не отправляет на Stepik. Для анализа сохраните `summary.csv` и `metrics.csv`.
""")
section("## 1. Настройки запуска")
code("""
# Достаточно одного из двух полей для исходных данных.
FOLDER_ID = ""  # @param {type:"string"}
DATA_DIR = ""  # @param {type:"string"}
RUN_NAME = "four_methods_v1"  # @param {type:"string"}
QUICK = False  # @param {type:"boolean"}
FINAL = "auto"  # @param ["auto", "off", "base", "ridge", "affine", "moe", "hard", "ridge_affine", "all"]
THREADS = 2  # @param {type:"integer"}
""")
section("""
- **DATA_DIR** можно указать вручную, например `/content/drive/MyDrive/Avito/data`. Нужны оригинальные `train.csv.gz`, `test.csv.gz` и `sample_submission.csv`.
- **QUICK** проверяет работу кода на 5% целых выдач в отдельной папке. Оценивать качество на этом режиме нельзя, поскольку разрушаются связи между выдачами. По умолчанию запускается полный расчёт.
- **FINAL** в режиме `auto` готовит файл при победе нового варианта на днях 2 и 3 и положительном изменении на разреженном дне 4. `off` заканчивает работу после сравнения. Чтобы подготовить конкретный вариант, выберите его вручную и снова выполните все ячейки. Результаты остальных моделей сохранятся.
""")
code("""
import os
import subprocess
import sys
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive")
if not RUN_NAME or not all(c.isalnum() or c in "_-" for c in RUN_NAME):
    raise ValueError("Используйте буквы, цифры, дефис или подчёркивание в RUN_NAME.")
if not 1 <= THREADS <= 8:
    raise ValueError("THREADS должен быть от 1 до 8.")
os.environ["OMP_NUM_THREADS"] = str(THREADS)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "lightgbm==4.6.0", "snowballstemmer==3.0.1", "rapidfuzz==3.14.3"],
               check=True)
""")
code("""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from types import SimpleNamespace
import base64
import gc
import hashlib
import json
import logging
import re
import shutil
import time
import zlib
import numpy as np
import pandas as pd
import sklearn
import lightgbm as lgb
import snowballstemmer
from rapidfuzz import fuzz
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

print("Python", sys.version.split()[0], "pandas", pd.__version__, "sklearn", sklearn.__version__, "LightGBM", lgb.__version__)
""")

section("""
## 2. Журнал и восстановление

Локальные файлы нужны для быстрых вычислений. Готовый результат копируется в Drive с расширением `.part`. После завершения записи файл получает постоянное имя и контрольную сумму. Если сессия прервётся посередине, при восстановлении такой этап не будет считаться готовым.
""")
code(excerpt("checkpoints", "def digest"))
code((ROOT / "analysis/colab_data.py").read_text().split("import digest\n", 1)[1])
code("""
mode = "quick" if QUICK else "full"
run = Path("/content/drive/MyDrive/AvitoRanking") / RUN_NAME / mode
local = Path("/content/avito_cache") / RUN_NAME / mode
store = Checkpoints(run, local)
if not (FOLDER_ID or DATA_DIR):
    raise ValueError("Введите FOLDER_ID или DATA_DIR в настройках.")
store.log.info("Папка запуска (%s)", run)
store.log.info("Режим %s, CPU %d, версия __BUILD__", mode, THREADS)
store.log.info("Свободно локально %.1f ГБ", shutil.disk_usage("/content").free / 1024**3)
data = copy_inputs(Path("/content/avito_inputs"), FOLDER_ID, DATA_DIR, store.log)
""")

section("""
## 3. Метрика и контрольная модель

Для каждой выдачи суммируем `target / log₂(позиция + 1)` в десятке и делим на результат идеального порядка. Метки 0, 1, 3 используются как есть. В среднее входят выдачи с действиями, включая те, где модель потеряла все действия за пределами десятки. При равном прогнозе раньше идёт меньший `item_id`.

Для сравнения используем LightGBM с 80 деревьями. Начинаем с половины логита pCTR. Внутри каждой выдачи применяем softmax с весами `target / IDCG`. При первой проверке на дне 4 модель получила 0,34427 на полной выборке и 0,31980 при редких повторах.
""")
code(excerpt("data", "KEYS =", "def read_data("))
code(excerpt("metric", "DISCOUNTS =") + "\n\n\n" + excerpt("report", "def paired_interval"))
code(excerpt("listwise", "def prior", "def predict("))
code("""
# Три открытия и один контакт при одинаковой сумме имеют разный идеальный DCG.
example = pd.DataFrame({"search_id": ["a"] * 3 + ["b"] * 3 + ["c"],
                        "item_id": list("1231231"), "target": [1, 1, 1, 3, 0, 0, 0]})
metric = NDCG(example)
assert metric.active.sum() == 2
assert metric.ideal[0] < metric.ideal[1]
assert np.isclose(metric.mean(example.target), 1)
print("Проверка NDCG@10 пройдена")
""")

section("""
## 4. Исходные признаки

Считаем статистики по всем строкам дня до отбора выдач с действием. Заголовки сравниваем по словам, основам, числам и символьным триграммам. Внутри выдачи учитываем цену, историю, конкурентов и отставание от лидеров. У повторных объявлений смотрим на изменение pCTR между разными выдачами. Это пакетный сценарий, он допускает доступ к признакам других показов того же дня. Их метки ни в один блок признаков не передаются.
""")
code(
    excerpt("features", "WORDS =", "HISTORY_KEYS =")
    + "\n\n\n"
    + excerpt("features", "@lru_cache", "def history_features(")
)
code(
    excerpt("features", "def peer_features", "def build_features(")
    + "\n\n\n"
    + excerpt("related", "def _daily_residuals")
)
code(excerpt("context", "PARTS ="))

section("""
## 5. Четыре метода

### 5.1. Ridge по заголовку и категории

Сколько обычно стоит такой товар и какой pCTR для него типичен? Одна половина объявлений обучает модель для другой половины. Разделяем по `item_id`, поэтому собственные показы не входят в обучение для этого товара. Хеширование слов и символьных фрагментов ограничивает размер матрицы. В итоговый ранкер передаём прогноз, остаток, его ранг и отклонение от медианы выдачи.
""")
code(excerpt("challengers", "def ridge_half", "def affine_features"))
section("""
### 5.2. Поправка на масштаб pCTR

Если pCTR вырос почти у всех общих объявлений, часть роста может объясняться контекстом выдачи. Для одного товара берём минимум три других общих объявления, оцениваем по ним линейную связь логитов `y ≈ a + b × x` и измеряем отклонение. При малом разбросе данных стягиваем коэффициент `b` к единице. Убираем сверхчастые товары, чтобы не создавать миллионы пар.
""")
code(excerpt("challengers", "def affine_features", "def mining_mask"))
section("""
### 5.3. Mixture of Experts и 5.4. Hard Negative Mining

- **moe** смешивает полный ранкер и эксперта без признаков повторов. В выдаче без повторов второй получает 80% веса. Когда доля повторов достигает 20%, используется только полный ранкер. Веса фиксированы до проверки.
- **hard** обучает ещё один ранкер на всех действиях, сложных отрицательных примерах из топ-10 pCTR и случайных 30% остальных строк. На проверке участвуют все кандидаты. В итоговом скоре у дополнительной модели 35% веса.
- **ridge_affine** объединяет первые два блока. **all** применяет к расширенным признакам отбор сложных примеров и смесь экспертов. Эксперт без повторов тоже получает Ridge.
""")
code(excerpt("challengers", "def mining_mask"))

section("""
## 6. Признаки по дням

Валидация в двух режимах. **full** использует все доступные повторные показы дня. **sparse** разделяет целые выдачи на группы и пересчитывает контекст повторов и поправку масштаба внутри каждой группы. Доля повторов приближается к тестовой. Ridge и остальные признаки остаются общими. Это проверка чувствительности к доступности повторов, а не имитация всех отличий теста.
""")
code(excerpt("stress", "def partition_searches", "def evaluate_density"))
code(excerpt("prepare_trials", "def blocks_for", "def prepare_split"))
code(excerpt("prepare_trials", "def prepare_split"))
code("""
prepare_split(store, data, quick=QUICK)
store.log.info("Признаки обучения готовы")
""")

section("""
## 7. Сравнение семи вариантов

| Проверка | Обучение | Пропускаем |
|---|---|---|
| День 2 | День 0 | День 1 |
| День 3 | Дни 0 и 1 | День 2 |
| День 4 | Дни 0, 1 и 2 | День 3 |

Между обучением и проверкой пропускаем сутки, чтобы учесть окно наблюдения за действиями. Для отбора по дням 2 и 3 даём 70% веса проверке с редкими повторами и 30% обычной проверке. Выбранную модель оцениваем на дне 4, который уже использовали при анализе ошибок. Парный bootstrap по выдачам не учитывает все зависимости между ними.
""")
code(excerpt("trials", "PARAMS =", "def predictions"))
code(excerpt("trials", "def predictions", "def validate_day"))
code(excerpt("trials", "def validate_day", "def build_candidate"))
code("""
summary, metrics, winner = validate(store, THREADS)
print("По дням 2 и 3 выбран вариант", winner)
display(summary.round(6))
display(metrics.loc[(metrics.day == 4) & (metrics["view"] == "sparse")].round(6))
if QUICK:
    print("Технический прогон. Для оценки используйте QUICK = False.")
else:
    observed = summary.loc["base", "day4_full"]
    if abs(observed - 0.34427233) > 0.002:
        print("Контроль отличается от прошлого запуска. Проверьте версии и параметры до отправки.")
""")
code("""
import matplotlib.pyplot as plt

differences = metrics[metrics["view"] == "sparse"].pivot(index="model", columns="day", values="delta")
ax = differences.drop(index="base").reindex([k for k in RECIPES if k != "base"]).plot.barh(
    figsize=(10, 5), color=["#a6c8c0", "#31897c", "#255173"], width=0.76)
ax.axvline(0, color="#253540", linewidth=1)
ax.set(xlabel="Изменение NDCG@10 относительно base", ylabel="", title="Проверка при редких повторах")
ax.legend(title="День")
ax.grid(axis="x", alpha=0.2)
plt.tight_layout()
with store.output("comparison.png") as path:
    plt.savefig(path, format="png", dpi=150, bbox_inches="tight")
plt.show()
""")

section("""
## 8. Финальное обучение и упаковка

Если выбран новый вариант и проверка подтверждает прирост, обучаем его на всех пяти днях. Для test обрабатываем каждый день отдельно. Код упаковки взят из `pack_submission.py` организаторов. Проверяем состав пар, конечность значений, отпечаток теста и 287 393 позиции. Файл остаётся на Google Диске.
""")
code(excerpt("trials", "def build_candidate"))
packer = (ROOT / "pack_submission.py").read_text()
code(
    packer[packer.index("CANDIDATE_KEY =") : packer.index("def main(")]
    + "\npacker = SimpleNamespace(align_predictions=align_predictions, pack_submission=pack_submission)"
)
code("""
candidate = winner if FINAL == "auto" else FINAL
if QUICK or FINAL == "off":
    print("Финальное обучение отключено.")
elif FINAL == "auto" and (winner == "base" or summary.loc[winner, "day4_delta"] <= 0):
    print("Улучшение не подтвердилось. Автоматически новый файл не готовим.")
else:
    result = build_candidate(store, data, candidate, packer, THREADS)
    print("Файл для ручной проверки", result)
    print("До отправки посмотрите на изменения по дням и доверительный интервал.")
print("Все результаты", run)
print("Результаты сохранены в summary.csv и metrics.csv. Ход расчёта записан в run.log.")
""")
section("""
### Как читать отчёты

- В `summary.csv` собраны оценки за дни 2 и 3 и результаты проверки на дне 4. Поле `day4_delta` показывает разницу с `base` при редких повторах.
- В `metrics.csv` записаны все 42 оценки, разницы с контрольной моделью, 95%-е интервалы, число выдач и промахов. Сравнить дни можно на графике `comparison.png`.
- По журналу `run.log` можно узнать, сколько времени занял каждый этап и какие расчёты удалось восстановить.
- Если сборка прошла успешно, для ручной проверки на Stepik используйте `submission-top10_имя.txt`.
""")
signature = hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode()).hexdigest()[:10]
doc = dict(
    cells=cells,
    nbformat=4,
    nbformat_minor=5,
    metadata={
        "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
        "colab": {"name": "avito_four_methods.ipynb", "provenance": []},
    },
)
(ROOT / "notebooks" / "avito_four_methods.ipynb").write_text(
    json.dumps(doc, ensure_ascii=False, indent=1).replace("__BUILD__", signature) + "\n"
)
