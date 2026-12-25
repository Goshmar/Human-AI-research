"""Графики B1 и B2 на основании отложенных прогнозов."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

INK, BLUE, TEAL, ORANGE = "#183349", "#205AA5", "#13736D", "#B24B1A"


def _style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)


def time_benchmark(metrics: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(10.8, 4.5), layout="constrained")
    axes = fig.subplots(1, metrics.wave.nunique(), sharey=True, squeeze=False)[0]
    for ax, (wave, data) in zip(axes, metrics.groupby("wave")):
        error = data.set_index("model").loc[["M0", "Human", "Direct", "A1"], "MAE_T"]
        bars = ax.bar(range(4), error, width=0.7, color=["#8899AB", BLUE, ORANGE, TEAL])
        ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in error], padding=4)
        ax.set_xticks(range(4), ["M0", "Разработчик", "Прямой", "A3 с подбором"])
        ax.set_ylim(0, 1.17 * metrics.MAE_T.max())
        ax.set_title(wave, color=INK)
        _style(ax)
    axes[0].set_ylabel("Средняя абсолютная ошибка, мин")
    fig.suptitle("Точность прогноза общего времени в METR", color=INK, fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=180)


def time_cases(predictions: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(10.8, 5.7), layout="constrained")
    axes = fig.subplots(1, predictions.wave.nunique(), sharex=True, sharey=True, squeeze=False)[0]
    values = predictions[["actual_T", "A1_T"]].to_numpy()
    logarithmic = values.min() > 0
    limits = (0.8 * values.min(), 1.2 * values.max())
    for ax, (wave, data) in zip(axes, predictions.groupby("wave")):
        if logarithmic:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.plot(limits, limits, "--", color=INK, lw=1.1)
        ax.scatter(data.actual_T, data.A1_T, alpha=0.55, color=BLUE, s=22, linewidths=0)
        ax.set(xlim=limits, ylim=limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{wave} (n = {len(data)})", color=INK)
        _style(ax)
        ax.grid(axis="x", alpha=0.18)
    fig.suptitle("Фактическое время и согласованный прогноз", color=INK, fontsize=15, fontweight="bold")
    fig.supxlabel("Фактическое время, мин", color=INK)
    fig.supylabel("Прогноз A3 по двум стадиям A1, мин", color=INK)
    fig.savefig(path, dpi=180)


def learning_gain(metrics: pd.DataFrame, path: Path) -> None:
    values = metrics.pivot(index="target", columns="model", values="MAE").loc[["Q", "C", "S"]]
    gain = 100 * (1 - values.Selected / values["median"].replace(0, np.nan))
    fig = Figure(figsize=(9.4, 4.3), layout="constrained")
    ax = fig.subplots()
    bars = ax.bar(
        ["Q · Балл задания", "C · Понимание кода", "S · Прирост знаний"],
        gain, width=0.58, color=TEAL,
    )
    ax.bar_label(bars, labels=[f"{v:.1f} %".replace(".", ",") for v in gain], padding=5)
    margin = max(1, gain.abs().max() * 0.2)
    ax.set_ylim(min(0, gain.min() - margin if gain.min() < 0 else 0), max(0, gain.max()) + margin)
    ax.set_ylabel("Снижение MAE относительно M0, %")
    fig.suptitle("Изменение ошибки после подбора модели на данных Bassner", color=INK,
                 fontsize=14, fontweight="bold")
    _style(ax)
    fig.savefig(path, dpi=180)


def make_figures(tables: dict[str, pd.DataFrame], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    time_benchmark(tables["time_metrics"], directory / "time_benchmark.png")
    time_cases(tables["time_oof"], directory / "time_actual_predicted.png")
    learning_gain(tables["learning_metrics"], directory / "learning_gain.png")
