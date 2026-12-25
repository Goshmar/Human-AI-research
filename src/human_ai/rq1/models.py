"""Регрессии времени. Результаты выражены как изменение длительности в процентах."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import EARLY, LATE


def fit_ols(features: pd.DataFrame, target: pd.Series, clusters=None):
    """МНК с ковариацией HC3 либо с кластеризацией по разработчику (CR1)."""
    design = features.assign(Intercept=1.0)[["Intercept", *features.columns]]
    x = design.to_numpy(dtype=float)
    n, p = x.shape
    if n <= p or np.linalg.matrix_rank(x) < p:
        raise ValueError("Недостаточно независимых наблюдений или признаков для МНК")
    x_inv = np.linalg.pinv(x)
    beta = x_inv @ target.to_numpy()
    residual = target.to_numpy() - x @ beta

    if clusters is None:
        # Диагональ матрицы влияния X X⁺ без выделения массива из n² элементов.
        leverage = np.sum(x * x_inv.T, axis=1)
        if np.any(np.isclose(leverage, 1)):
            raise ValueError("Нельзя вычислить HC3 при единичном рычаге наблюдения")
        adjusted = x_inv * (residual / (1 - leverage))
        cov = adjusted @ adjusted.T
    else:
        # Вклады повторных задач сначала суммируются внутри разработчика.
        codes, labels = pd.factorize(clusters)
        count = len(labels)
        if count < 2 or (codes < 0).any():
            raise ValueError("Для CR1 нужны как минимум два определённых кластера")
        by_cluster = np.zeros((count, p))
        np.add.at(by_cluster, codes, x_inv.T * residual[:, None])
        correction = (count / (count - 1)) * ((n - 1) / (n - p))
        cov = correction * by_cluster.T @ by_cluster

    terms = design.columns
    se = np.sqrt(np.diag(cov))
    width = norm.ppf(0.975) * se
    estimates = pd.DataFrame({
        "coef": beta, "p_value": 2 * norm.sf(np.abs(beta / se)),
        "ci_low": beta - width, "ci_high": beta + width,
    }, index=terms)
    r2 = 1 - np.sum(residual ** 2) / np.sum((target - target.mean()) ** 2)
    return estimates.rename_axis("term"), pd.DataFrame(cov, index=terms, columns=terms), r2


def wave_models(tasks: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Две отдельные модели и общая модель с взаимодействием доступа к ИИ и волны."""
    data = tasks.assign(log_est_no_ai=np.log(tasks.estimated_no_ai))
    effects, moderation = [], []
    for wave, group in data.groupby("wave"):
        x = group[["ai", "log_est_no_ai"]]
        fit, cov, _ = fit_ols(x, np.log(group.total_time))
        beta = fit.at["ai", "coef"]
        margin = 1.96 * np.sqrt(cov.at["ai", "ai"])
        effects.append({
            "study": f"METR {wave}", "tasks": len(group),
            "developers": group.developer_key.nunique(),
            "ai_time_effect_pct": 100 * np.expm1(beta),
            "ci95_low": 100 * np.expm1(beta - margin),
            "ci95_high": 100 * np.expm1(beta + margin),
        })

        known = group.dropna(subset=["prior_experience"])
        centered = known.prior_experience - known.prior_experience.mean()
        features = known[["ai", "log_est_no_ai"]].assign(
            familiarity=centered, interaction=known.ai * centered,
        )
        fit, _, r2 = fit_ols(features, np.log(known.total_time))
        moderation.append({
            "wave": wave, "n": len(known),
            "ai_coef_at_mean_experience": fit.at["ai", "coef"],
            "ai_x_experience_coef": fit.at["interaction", "coef"],
            "ai_x_experience_p": fit.at["interaction", "p_value"], "r2": r2,
        })

    late = data.wave.eq(LATE).astype(int)
    x = pd.DataFrame({
        "ai": data.ai, "late_wave": late, "ai:late_wave": data.ai * late,
        "log_est_no_ai": data.log_est_no_ai,
    })
    fit, cov, _ = fit_ols(x, np.log(data.total_time), clusters=data.developer_key)
    # В Late складываются два коэффициента. Дисперсия суммы включает ковариацию.
    contrasts = []
    for wave, terms in [(EARLY, ["ai"]), (LATE, ["ai", "ai:late_wave"])]:
        beta = fit.loc[terms, "coef"].sum()
        se = np.sqrt(cov.loc[terms, terms].to_numpy().sum())
        # Сохраняем точность квантилей исходного анализа для сопоставимости.
        margin = (norm.ppf(0.975) if wave == EARLY else 1.96) * se
        contrasts.append({
            "wave": wave, "ai_time_effect_pct": 100 * np.expm1(beta),
            "ci_low_pct": 100 * np.expm1(beta - margin),
            "ci_high_pct": 100 * np.expm1(beta + margin),
            "p_value": 2 * norm.sf(abs(beta / se)),
        })
    return {
        "A1_AI_time_effect": pd.DataFrame(effects),
        "rq2_ai_x_experience": pd.DataFrame(moderation),
        "metr_wave_interaction_model_cluster_robust": fit.reset_index(),
        "wave_ai_effects_cluster_robust": pd.DataFrame(contrasts),
    }
