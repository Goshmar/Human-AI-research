"""A3. Правила выбора прогноза по компонентам A2 и прототип для новых сессий.

METR даёт две стадии задачи. Только в B3 есть разметка активных интервалов.
Обучение на каждой из трёх выборок выполняется отдельно.
"""

import numpy as np
import pandas as pd

from .evaluation import group_splits, regress, require_columns
from .learning import MIN_GROUP_SIZE, group_median, predict
from .sessions import FEATURES

# Алгоритмы, выбранные по результатам B2. S здесь измерен сразу после работы.
EDUCATION = {"Q": "condition-median", "C": "median", "S": "pre-median"}
SESSION_INPUTS = [*FEATURES, "estimated_assigned"]
SESSION_TARGETS = ["T_total", "T_h", "V", "Q_func", "C"]


def component_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Карта решений для RQ3. Разные шкалы и выборки остаются в отдельных строках."""
    rows = []
    for wave in tables["time_audit"].wave:
        original = tables["time_metrics"].query("wave == @wave and model == 'A1'").iloc[0]
        fixed = tables["time_fixed_metrics"].query("wave == @wave").iloc[0]
        rework = tables["rework_metrics"].query(
            "wave == @wave and model == 'M0' and target == 'V after initial'"
        ).iloc[0]
        rows += [
            ("T_total", wave, "A3, подбор по A1", original.n, original.MAE_T, "мин"),
            ("T_total", wave, "A3, оценка человека сохранена", fixed.n, fixed.MAE_T, "мин"),
            ("V_post_review", wave, "M0 после реализации", original.n, rework.MAE_V, "мин"),
        ]
    for target, model in EDUCATION.items():
        score = tables["learning_metrics"].query("target == @target and model == @model").iloc[0]
        name = "S_short" if target == "S" else target
        scale = {"Q": "0…100", "C": "0…3", "S": "−6…6"}[target]
        rows.append((name, "Bassner", model, score.n, score.MAE, scale))
    joint = tables.get("joint_a3_metrics")
    rules = {
        "T_total": ("Оценка в назначенном режиме", "мин"),
        "T_h": ("A3, доля активного времени", "мин"),
        "V": ("M0, ограничение по T_h", "мин"),
        "Q_func": ("Медиана по режиму", "0…1"),
        "C": ("M0", "0…10"),
    }
    for target, (rule, unit) in rules.items():
        n, mae = 0, np.nan
        if joint is not None:
            score = joint.query("target == @target and model == 'A3'").iloc[0]
            n, mae = score.n, score.MAE
        rows.append((target, "B3", rule, n, mae, unit))
    rows.append(("S_transfer", "B3", "Проверка через 6–8 дней", 0, np.nan, "−10…10"))
    return pd.DataFrame(rows, columns=["component", "sample", "rule", "n", "MAE", "unit"])


def predict_education(train: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """B2. Обучающие данные из prepare_learning, новые содержат condition и pre."""
    require_columns(new, ["condition", "pre"], "Профиль учебного задания")
    if not new.condition.isin(["N", "I", "G"]).all() or not new.pre.between(0, 6).all():
        raise ValueError("Для B2 нужны режим N, I или G и входной балл от 0 до 6.")
    predictions = {
        target: predict(model, train, new, target) for target, model in EDUCATION.items()
    }
    return pd.DataFrame(predictions, index=new.index).rename(columns={"S": "S_short"})


def _valid_traces(train: pd.DataFrame) -> pd.DataFrame:
    """В расчёт доли входят только непрерывные сессии с измеренной активностью."""
    valid = train.trace_valid & train.T_total.gt(0) & train.T_h.between(0, train.T_total)
    return train.loc[valid]


def _active_share(train: pd.DataFrame, new: pd.DataFrame) -> np.ndarray:
    """Предсказываем долю активного времени для новой сессии."""
    traces = _valid_traces(train)
    if len(traces) < MIN_GROUP_SIZE:
        return np.full(len(new), np.nan)
    share = traces.T_h / traces.T_total
    inputs = [col for col in SESSION_INPUTS if traces[col].notna().any()]
    if not inputs:
        return np.full(len(new), np.nan)
    return np.clip(regress("Ridge", traces[inputs], share, new[inputs]), 0, 1)


def _median(train: pd.DataFrame, target: str) -> float:
    observed = train[target].dropna()
    return observed.median() if len(observed) >= MIN_GROUP_SIZE else np.nan


def predict_sessions(train: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """B3. Принимает размеченную историю и только начальные признаки новых попыток.

    При отсутствии оценки для назначенного режима нельзя распределить время.
    Q_func и C измерены в собственных шкалах B3. Данные студентов сюда не попадают.
    """
    require_columns(train, [*SESSION_INPUTS, *SESSION_TARGETS, "trace_valid"], "История B3")
    require_columns(new, SESSION_INPUTS, "Начальные признаки B3")
    train, new = train.copy(), new[SESSION_INPUTS].copy()
    for frame in (train, new):
        frame[SESSION_INPUTS] = frame[SESSION_INPUTS].apply(pd.to_numeric, errors="raise")
        estimate = frame.estimated_assigned.dropna()
        if not (np.isfinite(estimate) & estimate.gt(0)).all():
            raise ValueError("estimated_assigned должна быть положительной оценкой в минутах.")

    result = pd.DataFrame(index=new.index)
    result["T_total"] = new.estimated_assigned
    result["active_share"] = _active_share(train, new)
    result["T_h"] = result.T_total * result.active_share
    result["T_inactive"] = result.T_total - result.T_h
    # Проверка и исправления входят в активное время. Храним обе оценки V.
    result["V_median"] = _median(train, "V")
    result["V"] = np.minimum(result.V_median, result.T_h)
    scores = train.dropna(subset=["Q_func"])
    result["Q_func"] = np.nan
    if len(scores) >= MIN_GROUP_SIZE:
        result["Q_func"] = group_median(scores, new, "Q_func", ["ai_condition"])
    result["C"] = _median(train, "C")
    # Оценку переноса через неделю нельзя подменять краткосрочным изменением.
    result["S_transfer"] = np.nan
    return result


def validate_sessions(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Проверить фиксированные правила на отложенных разработчиках вместе с M0."""
    parts = []
    ids = ["session_id", "developer_id", "task_id"]
    for fold, (train, test) in enumerate(group_splits(labels, "developer_id")):
        forecast = predict_sessions(train, test[SESSION_INPUTS])
        result = test[ids + SESSION_TARGETS].copy()
        result["fold"] = fold
        result["human_T_total"] = test.estimated_assigned
        # Второй ориентир T_h использует тот же срок, что и A3. Меняется только
        # прогноз доли активности, чтобы отдельно проверить ценность признаков.
        traces = _valid_traces(train)
        typical = (traces.T_h / traces.T_total).median() if len(traces) >= MIN_GROUP_SIZE else np.nan
        result["typical_share_T_h"] = test.estimated_assigned * typical
        for target in SESSION_TARGETS:
            result[f"M0_{target}"] = _median(train, target)
        parts.append(result.join(forecast.add_prefix("A3_")))
    oof = pd.concat(parts, ignore_index=True)
    metrics = []
    for target in SESSION_TARGETS:
        models = ["M0", "A3"]
        if target == "T_total":
            models.append("human")
        if target == "T_h":
            models.append("typical_share")
        columns = [f"{model}_{target}" for model in models]
        observed = oof[[target, *columns]].dropna()
        for model, column in zip(models, columns):
            error = (observed[target] - observed[column]).abs()
            metrics.append((target, model, len(error), error.mean()))
    return pd.DataFrame(metrics, columns=["target", "model", "n", "MAE"]), oof
