"""Таблицы A1 и A2. Единица наблюдения — задача одного разработчика."""

import pandas as pd

from .data import EARLY, LATE


def time_summaries(tasks: pd.DataFrame, effects: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Описательные статистики по задачам положительной длительности."""
    sample = tasks.assign(
        study="METR " + tasks.wave,
        review_share=tasks.post_review_time / tasks.total_time,
    )
    time = sample.groupby(["study", "treatment"], as_index=False).agg(
        tasks=("task_id", "size"), developers=("developer_key", "nunique"),
        mean_initial_time=("initial_time", "mean"), median_initial_time=("initial_time", "median"),
        mean_total_time=("total_time", "mean"), median_total_time=("total_time", "median"),
        mean_post_review_time=("post_review_time", "mean"),
        median_post_review_time=("post_review_time", "median"),
        mean_review_share=("review_share", "mean"),
        mean_expected_ai_speedup_pct=("expected_ai_speedup_pct", "mean"),
    )
    experience = sample.groupby(["study", "prior_experience"], as_index=False).agg(
        tasks=("task_id", "size"), developers=("developer_key", "nunique"),
        mean_total_time=("total_time", "mean"), median_total_time=("total_time", "median"),
        mean_expected_ai_speedup=("expected_ai_speedup_pct", "mean"),
        median_expected_ai_speedup=("expected_ai_speedup_pct", "median"),
    )
    review = sample.loc[sample.review_observed].groupby(["study", "treatment"], as_index=False).agg(
        tasks=("task_id", "size"), mean_post_review=("post_review_time", "mean"),
        median_post_review=("post_review_time", "median"), mean_review_share=("review_share", "mean"),
    )
    review = review[["treatment", "tasks", "mean_post_review", "median_post_review", "mean_review_share", "study"]]
    late = sample.loc[sample.wave.eq(LATE)]
    effort = late.groupby("treatment", as_index=False).agg(
        tasks=("task_id", "size"), mean_effort=("perceived_effort", "mean"),
        median_effort=("perceived_effort", "median"),
    )
    # В таблице восприятия положительный знак означает ускорение. В регрессии — рост времени.
    observed_speedup = -effects.set_index("study").ai_time_effect_pct
    forecasts = sample.groupby("wave").expected_ai_speedup_pct.mean()
    perception = pd.DataFrame([
        ("Early: expected speedup before task", forecasts[EARLY]),
        ("Early: measured AI effect", observed_speedup[f"METR {EARLY}"]),
        ("Late: expected speedup before task", forecasts[LATE]),
        ("Late: retrospective perceived speedup", late.posthoc_perceived_ai_speedup_pct.mean()),
        ("Late: measured AI effect", observed_speedup[f"METR {LATE}"]),
    ], columns=["metric", "value_pct"])
    return {
        "A1_time_summary": time,
        "A1_experience_summary": experience,
        "A1_verification_review_burden": review,
        "A2_perceived_effort": effort,
        "A1_perceived_vs_measured": perception,
    }


def review_distribution(tasks: pd.DataFrame) -> pd.DataFrame:
    """Долю доработок оценить среди измеренных, длительность — среди ненулевых."""
    rows = []
    for (wave, treatment), group in tasks.groupby(["wave", "treatment"]):
        measured = group.post_review_time.dropna()
        positive = measured[measured.gt(0)]
        rows.append({
            "wave": wave, "treatment": treatment, "n_tasks": len(group),
            "n_review_observed": len(measured),
            "share_with_positive_review": measured.gt(0).mean(),
            "median_review_if_positive_min": positive.median(),
            "q25_if_positive_min": positive.quantile(0.25),
            "q75_if_positive_min": positive.quantile(0.75),
            "mean_review_if_positive_min": positive.mean(),
        })
    return pd.DataFrame(rows)


def calibration(tasks: pd.DataFrame) -> pd.DataFrame:
    """Положительная ошибка означает, что задача заняла больше ожидаемого."""
    valid = tasks.loc[tasks.forecast_assigned.gt(0) & tasks.total_time.gt(0)]
    rows = []
    for (wave, treatment), group in valid.groupby(["wave", "treatment"]):
        error = group.forecast_error_pct
        rows.append({
            "wave": wave, "treatment": treatment, "n": len(group),
            "median_forecast_error_pct": error.median(),
            "q25_pct": error.quantile(0.25), "q75_pct": error.quantile(0.75),
            "share_actual_above_forecast": error.gt(0).mean(),
        })
    return pd.DataFrame(rows)
