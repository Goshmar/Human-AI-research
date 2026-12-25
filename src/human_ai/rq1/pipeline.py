"""Единая точка запуска двух частей RQ1. Можно использовать из Python и Jupyter."""

from pathlib import Path
from warnings import warn

import pandas as pd

from .data import load_tasks
from .exploratory import cups_analysis, pilot_prediction
from .models import wave_models
from .plots import summary_plots, task_plots
from .summaries import calibration, review_distribution, time_summaries

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "data" / "rq1"
OUTPUT = ROOT / "results" / "rq1"


def analyze(data_dir: Path = INPUT, *, raw=False) -> dict[str, pd.DataFrame]:
    """Пересчитать результаты по исходным или очищенным данным METR."""
    tasks = load_tasks(data_dir, raw)
    sample = tasks.loc[tasks.total_time.gt(0) & tasks.estimated_no_ai.gt(0)]
    tables = wave_models(sample)
    tables.update(time_summaries(sample, tables["A1_AI_time_effect"]))
    tables["metr_tasks_harmonized"] = tasks
    tables["post_review_conditional_summary"] = review_distribution(tasks)
    tables["case_calibration_by_wave_treatment"] = calibration(sample)
    tables["rq2_predictive_baseline_corrected"] = pilot_prediction(sample)

    # Справочники описывают дизайн исследования. Мы не выдаём их за вычисленные метрики.
    for name in ["A2_metric_coverage", "benchmark_registry", "feature_dictionary"]:
        path = data_dir / f"{name}.csv"
        if path.is_file():
            tables[name] = pd.read_csv(path)
        else:
            warn(f"Нет справочника {path}. Расчёты METR выполнены без него.", stacklevel=2)

    cups_path = data_dir / "cups_interaction_profiles.csv"
    if cups_path.is_file():
        profiles = pd.read_csv(cups_path)
        tables["cups_interaction_profiles"] = profiles
        tables.update(cups_analysis(profiles))
    else:
        warn(f"Нет {cups_path}. Аудит и кластеризация CUPS пропущены.", stacklevel=2)
    return tables


def save_results(tables: dict[str, pd.DataFrame], output_dir: Path = OUTPUT, *, plots=True):
    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(table_dir / f"{name}.csv", index=False)

    if plots:
        figure_dir = output_dir / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        tasks = tables["metr_tasks_harmonized"]
        sample = tasks.loc[tasks.total_time.gt(0) & tasks.estimated_no_ai.gt(0)]
        task_plots(sample, figure_dir)
        summary_plots(sample, tables["A1_perceived_vs_measured"], figure_dir)
