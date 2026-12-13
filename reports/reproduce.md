# Локальный запуск и разработка

Все команды выполняются из корня проекта. Для локального запуска рекомендуется Python 3.12. Эти команды воспроизводят базовые эксперименты. Для финальной модели используйте [ноутбук Colab](../notebooks/avito_final_v3.ipynb).

## Запуск LightGBM с групповой нормировкой

Установите зависимости из корня проекта и запустите расчёт по дням. С готовыми параметрами можно пропустить команду `evaluate`. На двух ядрах CPU кеш позволяет переиспользовать 104 признака. Папка `runs/daily` занимает около 1 ГБ и исключена из Git. Положите `train.csv.gz`, `test.csv.gz`, `sample_submission.csv` и `packed_sample_submission.csv` в `data/`. [Файлы организаторов](https://disk.yandex.ru/d/j5Z5loitHyjUjg)

```bash
python -m pip install -e .
python -m avito_rank.daily --data data --cache runs/daily
python -m avito_rank.experiment evaluate --cache runs/daily --out runs/listwise
python -m avito_rank.experiment submit --cache runs/daily --selection reports/results/listwise.json --out runs/final
```

Для повторной проверки собственного выбора параметров подставьте `runs/listwise/selection.json` в последнюю команду. При смене набора данных или версии признаков пересоберите кеш. Первая серия и её команды описаны ниже.

## Запуск базовых моделей

Скачайте `train.csv.gz`, `test.csv.gz`, `sample_submission.csv` и `packed_sample_submission.csv` в `data/`. Упакованный пример используется для сверки отпечатка тестовых пар. [Папка с данными](https://disk.yandex.ru/d/j5Z5loitHyjUjg)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v

avito-rank run --data data --config configs/residual.json \
  --out runs/first_attempt --packed-sample data/packed_sample_submission.csv
```

Команда сохраняет профиль данных, метрики по дням, срезы, важности и параметры выбранной модели. `submission.csv` содержит скор для каждой пары из шаблона. Для проверки Stepik используется весь текст из `submission-top10.txt`. Упаковщик проверяет полноту пар и конечность прогноза. Для отправки код переобучает выбранный вариант на всех пяти днях.

Для отдельной проверки E5 установите дополнение `python -m pip install -e '.[semantic]'` и передайте `--config configs/semantic.json`. На полном наборе для кодирования заголовков понадобится существенно больше времени, базовый запуск на CPU использует только бустинги.

Для этапов отдельно доступны `profile`, `evaluate` и `submit`. Чтобы восстановить файл по опубликованной конфигурации и числу деревьев, выполните команду ниже.

```bash
avito-rank submit --data data --selection reports/results/selection.json \
  --out runs/submission --packed-sample data/packed_sample_submission.csv
```

Команды `avito-rank` создают новый каталог `--out`. Для повторной проверки чувствительности к составу дня выполните `python -m avito_rank.stress`. Отчёт появится в `runs/density.csv`.

В Colab загрузите архив `avito-ranking.zip` и откройте `notebooks/pipeline.ipynb`. На Kaggle поместите архив в рабочую папку. В ноутбуке задайте путь к данным, включите установку проекта и выберите режим. Сохранённые таблицы можно читать без обучения. В сводную таблицу также включены исторические прогоны из `configs/first_pass.json`, в том числе частичный запуск QuerySoftMax на дне 2. Для него результат на остальных днях отсутствует. Протокол `configs/residual.json` воспроизводит выбор финальной пары этой серии.

Для воспроизведения использовались Python 3.12, pandas 2.2.3, NumPy 2.3.5 и LightGBM 4.6.0. Данные организаторов сверены по отпечатку тестовых ключей из примера.

## Проверка и сборка ноутбуков

После изменения общих модулей пересоберите три автономных ноутбука в порядке их зависимостей. Базовый `pipeline.ipynb` хранит таблицы выполненного прогона и обновляется отдельно.

```bash
python -m pip install -e '.[dev]'
python analysis/build_notebooks.py
python analysis/plot_validation.py
ruff check src analysis tests
python -m unittest discover -s tests
```
