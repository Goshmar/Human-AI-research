"""Сравнение режимов доступа к ИИ на одинаковых осях."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from .data import LATE

BLUE, ORANGE, INK = "#205AA5", "#B24B1A", "#183349"
GROUPS = [(0, "Без доступа к ИИ", BLUE), (1, "С доступом к ИИ", ORANGE)]


def paired_scatter(data, x, y, groups, title, xlabel, ylabel, path, logarithmic=False):
    """Одинаковые границы обеих осей и линия точного прогноза в каждой панели."""
    fig = Figure(figsize=(11.2, 6.45))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.15, top=0.84, wspace=0.10)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    lower, upper = data[[x, y]].min().min(), data[[x, y]].max().max()
    if logarithmic:
        limits = lower * 0.75, upper * 1.25
    else:
        limits = lower - 0.2, upper + 0.2

    for ax, (subset, name, color) in zip(axes, groups):
        if logarithmic:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_major_formatter(ScalarFormatter())
        else:
            ax.axhline(0, color="#A6B4C0", lw=0.9)
            ax.axvline(0, color="#A6B4C0", lw=0.9)
        ax.plot(limits, limits, color=INK, ls="--", lw=1.1)
        ax.scatter(subset[x], subset[y], s=26, alpha=0.62, color=color, linewidths=0)
        ax.set(xlim=limits, ylim=limits)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(axis="y", labelleft=True)
        ax.set_title(f"{name} (n = {len(subset)})", color=color, pad=10)
        ax.grid(alpha=0.18)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(title, color=INK, fontsize=15, fontweight="bold")
    fig.supxlabel(xlabel, color=INK, y=0.035)
    fig.supylabel(ylabel, color=INK, x=0.013)
    fig.savefig(path, dpi=180)


def task_plots(tasks: pd.DataFrame, directory: Path):
    """Один кейс — одна задача. До и после сопоставляются внутри одной строки."""
    for wave, data in tasks.loc[tasks.forecast_assigned.gt(0)].groupby("wave"):
        groups = [(data.loc[data.ai.eq(code)], name, color) for code, name, color in GROUPS]
        paired_scatter(
            data, "forecast_assigned", "total_time", groups,
            f"METR {wave}   •   Ожидаемая и фактическая длительность задачи",
            "Оценка до начала работы, мин", "Фактическое время, мин",
            directory / f"{wave}_start_end_time_scatter.png", logarithmic=True,
        )

    late = tasks.loc[
        tasks.wave.eq(LATE) & tasks.estimated_ai.gt(0) & tasks.estimated_other_treatment.gt(0)
    ].copy()
    late["expected"] = np.log(late.estimated_ai / late.estimated_no_ai)
    # Логарифм отношения симметричен для равного ускорения и замедления.
    late["perceived"] = np.log(late.total_time / late.estimated_other_treatment)
    late.loc[late.ai.eq(0), "perceived"] *= -1
    groups = [
        (late.loc[late.is_panel.eq(True)], "Участвовали в первой волне", BLUE),
        (late.loc[late.is_panel.eq(False)], "Новые участники", ORANGE),
    ]
    paired_scatter(
        late, "expected", "perceived", groups, "METR Late-2025   •   Оценки влияния ИИ на время",
        "До задачи, ln(время с ИИ / время без ИИ)",
        "После задачи, ln(время с ИИ / время без ИИ)",
        directory / "Late_expected_vs_posthoc_logratio_scatter.png",
    )


def summary_plots(tasks, perception, directory):
    fig = Figure(figsize=(10, 5), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (wave, data) in zip(axes, tasks.groupby("wave")):
        durations = [data.loc[data.ai.eq(code), "total_time"] for code, _, _ in GROUPS]
        boxes = ax.boxplot(durations, patch_artist=True, widths=0.45,
                           medianprops={"color": INK, "linewidth": 2},
                           flierprops={"markersize": 3, "alpha": 0.6})
        for box, (_, _, color) in zip(boxes["boxes"], GROUPS):
            box.set_facecolor(color)
            box.set_alpha(0.6)
        ax.set_xticks([1, 2], [name for _, name, _ in GROUPS])
        ax.grid(axis="y", alpha=0.2)
        ax.set_title(wave, color=INK)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Время реализации, мин")
    fig.suptitle("Длительность задач METR", color=INK, fontsize=15, fontweight="bold")
    fig.savefig(directory / "total_time_by_treatment.png", dpi=180)

    fig = Figure(figsize=(9.8, 4.3), layout="constrained")
    ax = fig.subplots()
    names = ["Early · до задачи", "Early · по модели", "Late · до задачи",
             "Late · после задачи", "Late · по модели"]
    values = perception.value_pct.to_numpy()
    bars = ax.barh(names, values, color=[BLUE, ORANGE, BLUE, BLUE, ORANGE], height=0.65)
    ax.bar_label(bars, labels=[f"{v:+.2f} %".replace(".", ",") for v in values], padding=5)
    ax.axvline(0, color=INK, lw=1)
    ax.invert_yaxis()
    ax.set_xlim(min(values.min(), 0) - 8, max(values.max(), 0) + 8)
    ax.set_xlabel("Сокращение времени, %  (отрицательное значение означает замедление)")
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.set_title("Оценки разработчиков и результат регрессии", color=INK, fontsize=15, pad=12)
    fig.savefig(directory / "perceived_vs_measured.png", dpi=180)
