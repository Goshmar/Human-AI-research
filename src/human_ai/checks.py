"""Сверка опубликованных значений RQ1 и перехода от RQ1 к RQ2."""

from pathlib import Path

import pandas as pd

from .rq1.pipeline import ROOT


def sorted_tasks(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["wave", "task_id"]
    if frame.duplicated(keys).any():
        raise ValueError("Задача повторяется внутри одной волны METR.")
    return frame.sort_values(keys, ignore_index=True)


def check_metr_input(tasks: pd.DataFrame) -> None:
    """Проверяем все десять полей, пришедших из RQ1 в B1."""
    sample = pd.read_csv(ROOT / "data/rq2/metr_input.csv")
    pd.testing.assert_frame_equal(
        sorted_tasks(tasks[sample.columns]), sorted_tasks(sample),
        check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-10,
        obj="RQ1 → B1",
    )


def check_rq1(output: Path) -> int:
    """Сравниваем CSV после записи, чтобы проверить и экспорт, и расчёт."""
    files = sorted((ROOT / "reference/rq1").rglob("*.csv"))
    if len(files) != 20:
        raise ValueError("Для сверки RQ1 нужны 20 исходных таблиц.")
    for file in files:
        expected = pd.read_csv(file)
        result = pd.read_csv(output / "tables" / file.name)
        if file.stem == "metr_tasks_harmonized":
            check_metr_input(result)
            expected, result = sorted_tasks(expected), sorted_tasks(result)
        if file.stem == "wave_ai_effects_cluster_robust":
            # В архиве нет p для контраста Late. Проверяем это число отдельно.
            late = expected.wave.eq("Late-2025") & expected.p_value.isna()
            if late.any():
                value = result.loc[late, "p_value"].item()
                if abs(value - 0.40176675666) > 1e-8 or pd.isna(value):
                    raise AssertionError(f"Неверное значение p для Late ({value}).")
                result.loc[late, "p_value"] = float("nan")
        pd.testing.assert_frame_equal(
            result, expected, check_dtype=False, check_exact=False,
            rtol=1e-7, atol=1e-10, obj=file.name,
        )
    return len(files)
