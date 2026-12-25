# От исходных файлов к воспроизводимым расчётам

Пять исходных ноутбуков сведены в три сценария. Код подготовки данных, оценки моделей и построения графиков находится в модулях. В ноутбуках остались вопросы исследования, вызовы функций, таблицы и пояснения.

| Исходная работа | Точка входа | Где смотреть код |
|---|---|---|
| RQ1_Analysis.ipynb | [01_rq1](../notebooks/01_rq1.ipynb) | [Подготовка METR](../src/human_ai/rq1/data.py), [статистические модели](../src/human_ai/rq1/models.py) и [сводки](../src/human_ai/rq1/summaries.py) |
| RQ1_multitable_v3.ipynb | [01_rq1](../notebooks/01_rq1.ipynb) | [Сопоставление волн](../src/human_ai/rq1/models.py), [пилотная модель и профили](../src/human_ai/rq1/exploratory.py), [графики](../src/human_ai/rq1/plots.py) |
| RQ2_A3.ipynb | [02_rq2](../notebooks/02_rq2.ipynb) | [Время](../src/human_ai/rq2/metr.py), [обучение](../src/human_ai/rq2/learning.py), [оценка прогнозов](../src/human_ai/rq2/evaluation.py) и [собственные сессии](../src/human_ai/rq2/sessions.py) |
| Explore_dataset.ipynb | [03_sources](../notebooks/03_sources.ipynb) | [Сессии CUPS](../src/human_ai/sources/cups.py) |
| Get_PromptEval_dataset.ipynb | [03_sources](../notebooks/03_sources.ipynb) | [Варианты запросов](../src/human_ai/sources/prompts.py) |

## Как связаны архивы

В [reference/rq1](../reference/rq1) сохранены исходные таблицы и графики, в том числе расчёты из вложенного архива в папке `derived`. [reference/rq2](../reference/rq2) содержит исходные таблицы, изображения и версии библиотек. Документы в [docs](.) — итоговые версии автора. Подробные правила фильтрации есть в [RQ1](rq1.md) и [RQ2](rq2.md).

`python run.py all --check` пересчитывает результаты и проверяет 20 CSV из RQ1 и 11 CSV из RQ2. В число файлов входят также словари и проекции данных. Для общей таблицы задач порядок строк несущественен. [Проверка](../src/human_ai/checks.py) сопоставляет уникальные пары `wave` и `task_id`, затем сравнивает все десять полей, которые получает RQ2. Числа с плавающей точкой сравниваются с допуском. Пустое значение p в строке Late общей регрессии пересчитано отдельно (0,40177). В отличие от архивной версии, в результаты RQ1 добавлена таблица оценки качества кластеризации по силуэту.

## CUPS

Из [данных Microsoft](https://github.com/microsoft/coderec_programming_states) отобраны пять полей, нужных для расчёта профилей. [Локальный CSV](../data/auxiliary/cups_events.csv) содержит 3 490 событий из 21 сессии. Для каждой сессии длительность состояния делится на сумму длительностей всех состояний, включая не показанные в таблице. Каждая сессия имеет одинаковый вес при усреднении. Принятие и отклонение подсказок считаются по количеству решений.

У трёх признаков в старом файле было по 21 нулю из-за несовпадения названий состояний. После проверки получены следующие значения.

| Признак | Метка CUPS | Средняя доля времени |
|---|---|---:|
| verification_share | Thinking/Verifying Suggestion (A) | 20,70% |
| manual_coding_share | Writing New Functionality (Z) | 13,62% |
| ai_edit_share | Editing Last Suggestion (X) | 11,35% |

Состояние A включает размышление над предложением. Его длительность не измеряет понимание кода. [Проверенные профили](../results/auxiliary/cups_profiles_checked.csv) сохранены отдельно от [профилей исходного отчёта](../data/rq1/cups_interaction_profiles.csv). Поэтому пересчёт исходной кластеризации опирается на те же четыре изменяющихся признака, что и в RQ1.

## CodePromptEval

[Исходная таблица](https://github.com/icetlab/CodePromptEval/blob/main/CodePromptEval/CodePromptEval.csv) описывает 221 задачу и 32 варианта запроса для каждой. В [компактной версии](../data/auxiliary/prompt_flags.csv) сохранены идентификаторы и флаги. Номер P1–P32 восстанавливается по пяти признакам согласно [таблице I Khojah и соавторов](https://arxiv.org/abs/2412.20545). В старом варианте номер искался в имени общего CSV. Теперь код учитывает примеры, пошаговое рассуждение, роль, перечень библиотек и сигнатуру функции. Отдельно проверяется, что флаги zero-shot и few-shot противоположны.

[Таблица вариантов](../results/auxiliary/prompt_variants.csv) показывает комбинации, [таблица по задачам](../results/auxiliary/prompt_design.csv) содержит 7 072 строки. Это возможные условия для RQ3. Здесь нет измерения эффекта стратегии на человека.

## Полные выгрузки по желанию

Следующие команды выполняются из корня репозитория в Bash и обращаются к GitHub.

```bash
PYTHONPATH=src python -m human_ai.sources.cups --download --output-dir results/private
PYTHONPATH=src python -m human_ai.sources.prompts --download --output-dir results/private
```

Для локального файла замените `--download` на `--pickle путь/к/data_labeled_study.pkl` для CUPS или `--csv путь/к/CodePromptEval.csv` для CodePromptEval. Содержимое сверяется с контрольной суммой в соответствующем модуле до чтения файла. Если версия изменилась, обработка останавливается. Полный CSV запросов и его ZIP появятся в `results/private`. Архив содержит один CSV с коротким именем.
