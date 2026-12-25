"""Общая схема двух волн METR. Все длительности заданы в минутах."""

from pathlib import Path

import numpy as np
import pandas as pd

EARLY = "Early-2025"
LATE = "Late-2025"
TREATMENTS = {0: "AI-disallowed", 1: "AI-allowed"}

# Первый набор названий встречается в опубликованных CSV, второй — в выгрузках Colab.
ALIASES = {
    "dev_id": "developer_id_raw",
    "developerId": "developer_id_raw",
    "developer_id": "developer_id_raw",
    "issue_id": "task_id",
    "id": "task_id",
    "ai_treatment": "ai",
    "treatmentAssignment": "treatment",
    "prior_task_exposure_1_to_5": "prior_experience",
    "Prior Task Exposure (1-5)": "prior_experience",
    "priorExperience": "prior_experience",
    "external_resource_needs_1_to_3": "external_resource_needs",
    "predicted_time_no_ai": "estimated_no_ai",
    "estimatedTimeWithoutAI": "estimated_no_ai",
    "estimated_time_no_ai": "estimated_no_ai",
    "predicted_time_ai_allowed": "estimated_ai",
    "estimatedTimeWithAI": "estimated_ai",
    "estimated_time_ai": "estimated_ai",
    "initial_implementation_time": "initial_time",
    "initialImplementationTime": "initial_time",
    "post_review_implementation_time": "post_review_time",
    "postReviewImplementationTime": "post_review_time",
    "estimated_time_other_treatment": "estimated_other_treatment",
    "estimatedTimeOtherTreatment": "estimated_other_treatment",
    "perceivedEffort": "perceived_effort",
    "isPanelDeveloper": "is_panel",
    "is_panel_developer": "is_panel",
}

COLUMNS = [
    "wave", "developer_id_raw", "task_id", "ai", "treatment", "prior_experience",
    "external_resource_needs", "estimated_ai", "estimated_no_ai", "initial_time",
    "post_review_time", "status", "is_panel", "perceived_effort", "estimated_other_treatment",
]


def prepare_wave(source: pd.DataFrame, wave: str) -> pd.DataFrame:
    """Согласовать поля, отбросить незавершённые задачи, проверить назначенный режим."""
    data = source.rename(columns=ALIASES).copy()
    data["wave"] = wave
    if wave == EARLY:
        data["status"] = "complete"
        # Условность исходного словаря. Участие в Late из этого флага не следует.
        data["is_panel"] = True
        data["perceived_effort"] = np.nan
        data["estimated_other_treatment"] = np.nan
        if "treatment" not in data:
            data["treatment"] = data["ai"].map(TREATMENTS)
    elif wave == LATE:
        data = data.loc[data["status"].eq("complete")].copy()
        data["external_resource_needs"] = np.nan
        if "ai" not in data:
            data["ai"] = data["treatment"].map({v: k for k, v in TREATMENTS.items()})
    else:
        raise ValueError(f"Неизвестная волна METR: {wave}")

    missing = set(COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"{wave}: отсутствуют столбцы {sorted(missing)}")
    if data[["developer_id_raw", "task_id", "initial_time", "ai", "is_panel"]].isna().any().any():
        raise ValueError(f"{wave}: пропущены обязательные данные задачи")
    if not data["ai"].map(TREATMENTS).eq(data["treatment"]).all():
        raise ValueError(f"{wave}: противоречие в кодировке доступа к ИИ")
    if data[["initial_time", "post_review_time"]].lt(0).any().any():
        raise ValueError(f"{wave}: отрицательная длительность")
    data["developer_id_raw"] = data["developer_id_raw"].astype(str)
    data["task_id"] = data["task_id"].astype(str)
    return data[COLUMNS]


def harmonize(early: pd.DataFrame, late: pd.DataFrame) -> pd.DataFrame:
    """Одна строка на задачу. Совпадение ID в разных волнах не связывает участников."""
    data = pd.concat([prepare_wave(early, EARLY), prepare_wave(late, LATE)], ignore_index=True)
    if data.duplicated(["wave", "task_id"]).any():
        raise ValueError("Повторяющаяся задача внутри одной волны METR")
    data["developer_key"] = data.wave + "::" + data.developer_id_raw

    # Пропуск заменяется нулём только в сумме, как в основной спецификации RQ1.
    data["total_time"] = data.initial_time + data.post_review_time.fillna(0)
    with_ai = data.ai.eq(1)
    data["forecast_assigned"] = data.estimated_ai.where(with_ai, data.estimated_no_ai)
    baseline = data.estimated_no_ai.where(data.estimated_no_ai > 0)
    data["expected_ai_speedup_pct"] = 100 * (1 - data.estimated_ai / baseline)
    forecast = data.forecast_assigned.where(data.forecast_assigned > 0)
    data["forecast_error_pct"] = 100 * (data.total_time / forecast - 1)
    data["review_observed"] = data.post_review_time.notna()
    data["review_positive"] = data.post_review_time.gt(0).where(data.review_observed).astype(float)

    # В Late участник оценивал длительность в альтернативном режиме уже после работы.
    other = data.estimated_other_treatment.where(data.estimated_other_treatment > 0)
    actual = data.total_time.where(data.total_time > 0)
    ratio = actual.where(with_ai, other) / other.where(with_ai, actual)
    data["posthoc_perceived_ai_speedup_pct"] = 100 * (1 - ratio)
    return data


def load_tasks(directory: Path, raw: bool = False) -> pd.DataFrame:
    """По умолчанию использовать локальные выгрузки. Для исходных CSV METR есть --raw."""
    if raw:
        return harmonize(
            pd.read_csv(directory / "data_complete.csv"),
            pd.read_csv(directory / "data.csv"),
        )
    # В очищенной Late отсутствует одна завершённая задача нулевой длительности.
    # Она нужна для доли доработок среди всех задач, но не для log(T).
    late = pd.concat([
        pd.read_csv(directory / "metr_late_complete_clean.csv"),
        pd.read_csv(directory / "metr_late_zero_time.csv"),
    ], ignore_index=True)
    return harmonize(pd.read_csv(directory / "metr_early_clean.csv"), late)
