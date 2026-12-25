# Human-AI-research

## The purpose of the project

Сколько времени разработчик тратит на задачу с ИИ и сколько уходит на исправления после проверки? исследует эффективность совместной работы разработчика и ИИ.

1. **RQ1. Описать** изменение трудозатрат, состава работы и свойств кода при доступе к ИИ.
2. **RQ2. Предсказать** общее время, доработку и доступные показатели качества, понимания и навыков.
3. **RQ3. Оптимизировать** распределение работы и контроля между человеком и ИИ. Для этого этапа подготовлены формы сбора данных. Эксперимент ещё предстоит.

[Статья на английском](paper/preprint.pdf) · [Резюме на одну страницу](paper/one_page.pdf) · [Презентация ИТМО](slides/ITMO_Human_AI.pdf)

## Table of Contents

- [Core features](#core-features)
- [Installation](#installation)
- [Examples](#examples)
- [Project Structure](#project-structure)
- [Documentation](#documentation)
- [Getting started](#getting-started)
- [License](#license)
- [Acknowledgments](#acknowledgments)
- [Contacts](#contacts)
- [Citation](#citation)
- [Examples of good README's](#examples-of-good-readmes)

## Core features

- **A1. Модель трудозатрат.** Разделяет изучение задачи, постановку запроса, генерацию и ожидание, проверку, исправления и интеграцию. Данные METR позволяют проверить две части этой модели — первоначальную реализацию и дальнейшую доработку.
- **A2. Система показателей.** Различает активное время разработчика, общую длительность, качество кода, нагрузку на проверку, понимание и сохранение навыков. Для каждого показателя указано, какие данные его измеряют.
- **A3. Прогноз.** Сравнивает медиану, оценку разработчика, независимые прогнозы и прогноз с условием равенства суммы этапов общему времени. Задачи одного разработчика целиком попадают в обучение или проверку на каждом разбиении.
- **Воспроизводимость.** Команда сверки проверяет 31 архивную таблицу и передачу 1 074 записей METR из RQ1 в RQ2. Отдельно проверяются метки CUPS и 32 варианта запроса CodePromptEval.

## Installation

Для расчётов использовался Python 3.12. В терминале откройте корневую папку распакованного проекта и создайте окружение.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

В Windows PowerShell для активации используйте `.venv\Scripts\Activate.ps1`. После установки зависимостей основные расчёты работают без сети. Чтобы посмотреть готовые таблицы, статью и графики, устанавливать Python не нужно.

## Examples

```bash
python run.py rq1 --check
python run.py rq2 --check
```

В первой волне METR при доступе к ИИ расчётная длительность задачи выросла на **18,22%** (95% ДИ от +0,66% до +38,85%). Во второй волне оценка составила **−5,82%** (от −15,85% до +5,40%). Во втором случае данные допускают как ускорение, так и замедление. [Расчёт RQ1](results/rq1/tables/A1_AI_time_effect.csv) учитывает исходную оценку длительности без ИИ.

В RQ2 проверяются прогнозы на задачах с измеренным временем обеих стадий. В таблице приведена средняя абсолютная ошибка (MAE) в минутах. Чем она меньше, тем точнее прогноз.

| Прогноз | Early, 230 задач | Late, 827 задач |
|---|---:|---:|
| M0, медиана обучающей выборки | 72,65 | 136,54 |
| Оценка разработчика | 60,08 | **92,27** |
| Прямой прогноз | **59,38** | 97,40 |
| A3 с согласованными этапами | 60,42 | 97,33 |

![Сравнение ошибок прогноза времени по двум волнам METR](reference/rq2/figures/time_benchmark.png)

В исходном графике и CSV временная часть A3 обозначена `A1` по модели трудозатрат. Её ошибка ниже ошибки M0 на **16,8% и 28,7%**. Это снижение ошибки прогноза. По этим процентам нельзя судить, сколько рабочего времени сэкономил ИИ. [Интервалы разницы ошибок](results/rq2/tables/time_bootstrap.csv) при сравнении с разработчиком включают ноль в обеих волнах.

[Отдельная проверка на учебных данных](docs/rq2.md) охватывает 278 записей. Авторы первичного исследования анализировали 275 участников. Расчёты по локальной выборке предварительные. Данные студентов не объединены с задачами METR.

## Project Structure

| Каталог | Содержимое |
|---|---|
| [src/human_ai](src/human_ai) | Модули RQ1 и RQ2, обработка источников, проверка результатов |
| [notebooks](notebooks) | Три пошаговых сценария для Jupyter и Google Colab |
| [data](data) | Входные CSV по этапам и [пустые формы RQ3](data/rq3) |
| [reference](reference) | Копии исходных таблиц и рисунков из архивов исследования |
| [results](results) | Пересчитанные таблицы, прогнозы и рисунки. Для [результатов RQ3](results/rq3) выделена отдельная папка |
| [tests](tests) | Проверки отбора данных, моделей и экспорта |
| [docs](docs) | Итоговые отчёты, план работ и описание расчётов |
| [paper](paper) | Препринт, одностраничное резюме и исходники LaTeX |
| [slides](slides) | Презентация, PDF и текст выступления |
| [licenses](licenses) | Условия использования материалов из внешних источников |

## Documentation

- [План работ](docs/research_plan.pdf)
- [Итоговый RQ1](docs/RQ1.docx) и [разбор выборки и расчётов](docs/rq1.md)
- [Итоговый RQ2](docs/RQ2.docx) и [сравнение моделей](docs/rq2.md)
- [Источники, изменения в обработке и полные выгрузки](docs/sources.md)
- [Подготовка данных для RQ3](data/rq3/README.md)
- [Сборка статьи в LaTeX](paper/README.md)
- [Редактируемые слайды](slides/ITMO_Human_AI.pptx) и [текст доклада](slides/talk.md)

## Getting started

Для полного воспроизведения выполните две команды из корневой папки. Первая запишет результаты в `results/` и сверит их с архивом. Вторая запустит автоматические тесты.

```bash
python run.py all --check
python run.py test
```

Для записи в новую папку добавьте `--output-dir results/repeat`. Флаг `--no-plots` отключает построение графиков. Чтобы пересчитать только CUPS и CodePromptEval, выполните `python run.py sources`.

В Google Colab откройте [RQ1](notebooks/01_rq1.ipynb), [RQ2](notebooks/02_rq2.ipynb) или [подготовку источников](notebooks/03_sources.ipynb). По запросу первой ячейки загрузите ZIP всего репозитория. Выполняйте ячейки по порядку. В конце первых двух ноутбуков формируется архив результатов.

## License

Авторская лицензия на код и тексты проекта пока не выбрана. Условия для данных, шаблона и сторонних материалов приведены [отдельно](licenses/README.md).

## Acknowledgments

Научный руководитель — Сергей В. Ковальчук, Университет ИТМО. Для анализа использованы открытые материалы [METR Early](https://github.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs), [METR Late](https://github.com/METR/Measuring-Late-2025-AI-on-OSS-Devs), [Bassner и соавторов](https://doi.org/10.5281/zenodo.23598858), [Microsoft CUPS](https://github.com/microsoft/coderec_programming_states) и [CodePromptEval](https://github.com/icetlab/CodePromptEval).

## Contacts

Георгий Васильевич Будник · Университет ИТМО · магистратура «ИИ в промышленности», J4150 · [g-budnik@list.ru](mailto:g-budnik@list.ru)

Вопросы по воспроизведению можно направить через [GitHub Issues](https://github.com/Goshmar/Human-AI-research/issues).

## Citation

```bibtex
@unpublished{budnik2026effort,
  author = {Budnik, Georgii},
  title  = {Forecasting Developer Effort with {AI} Assistance: When Do Phase Estimates Add Up?},
  year   = {2026},
  note   = {Preprint, ITMO University},
  url    = {https://github.com/Goshmar/Human-AI-research}
}
```

# Examples of good README's

- [PyTorch](https://github.com/pytorch/pytorch)
- [scikit-learn](https://github.com/scikit-learn/scikit-learn)
- [FEDOT](https://github.com/aimclub/FEDOT)
