"""B3. Разметка собственных наблюдений. Этот протокол не применяется к B1 и B2."""

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score

from .evaluation import group_splits, pipeline, probability, regress, require_columns

PHASES = ["understand", "specify", "generate_wait", "review", "debug_fix", "integrate"]
FEATURES = [
    "experience_years", "baseline_skill", "familiarity", "estimated_no_ai",
    "complexity_rating", "estimated_modules", "information_need", "ai_condition",
]
COMPREHENSION = ["C_explain", "C_predict", "C_locate", "C_modify", "C_debug"]
OUTCOMES = ["T_h", "T_total", "Q_func", "Q_maint", "Q_critical", "V", "C", "S"]
SESSION_COLUMNS = [
    "session_id", "developer_id", "task_id", "status", "duration_min", "deadline_min",
    *FEATURES, "estimated_assigned", "n_tests", "n_passed", "maintainability_score", "critical_defect",
    *COMPREHENSION, "transfer_score", "transfer_day",
]
EVENT_COLUMNS = ["session_id", "start_min", "end_min", "phase", "human_active"]
LIMITS = {"Q_func": (0, 1), "Q_maint": (0, 4), "C": (0, 10), "S": (-10, 10)}
TOLERANCE = 1e-6


def _time_labels(row: pd.Series, events: pd.DataFrame) -> dict:
    """Разрывы или перекрытия делают фазовые оценки недоступными. Часы независимы."""
    duration, deadline = row.duration_min, row.deadline_min
    valid = (
        row.status != "withdrawn"
        and pd.notna(duration) and pd.notna(deadline)
        and np.isfinite(duration) and np.isfinite(deadline)
        and 0 < duration <= deadline + TOLERANCE
    )
    if row.status == "timeout" and valid and abs(duration - deadline) > TOLERANCE:
        raise ValueError(f"В сессии {row.session_id} время истечения не совпало с лимитом.")
    labels = {
        "T_total": duration if valid else np.nan,
        "trace_valid": False, "T_h": np.nan, "V": np.nan,
    }
    for phase in PHASES:
        labels[f"phase_{phase}"] = np.nan
        labels[f"active_{phase}"] = np.nan
    if not valid or events.empty:
        return labels

    events = events.sort_values("start_min")
    start = events.start_min.to_numpy(float)
    end = events.end_min.to_numpy(float)
    complete = (
        events.phase.isin(PHASES).all() and events.human_active.isin([0, 1]).all()
        and np.isfinite(start).all() and np.isfinite(end).all()
        and (end > start).all()
        and abs(start[0]) < TOLERANCE and abs(end[-1] - duration) < TOLERANCE
        and np.allclose(start[1:], end[:-1], atol=TOLERANCE, rtol=0)
    )
    if not complete:
        return labels

    elapsed = end - start
    active = elapsed * events.human_active.to_numpy(float)
    if not np.isclose(elapsed.sum(), duration, atol=TOLERANCE, rtol=0):
        return labels
    for phase in PHASES:
        mask = events.phase.eq(phase).to_numpy()
        labels[f"phase_{phase}"] = elapsed[mask].sum()
        labels[f"active_{phase}"] = active[mask].sum()
    labels["T_h"] = active.sum()
    labels["V"] = labels["active_review"] + labels["active_debug_fix"]
    labels["trace_valid"] = True
    return labels


def _outcome_labels(row: pd.Series) -> dict:
    """Шкалы качества, понимания и переноса навыка оцениваются раздельно."""
    labels = {k: np.nan for k in ["Q_func", "Q_maint", "Q_critical", "C", "S"]}
    if row.status == "withdrawn":
        return labels
    total, passed = row.n_tests, row.n_passed
    if pd.notna(total) and pd.notna(passed) and total > 0 and 0 <= passed <= total:
        labels["Q_func"] = passed / total
    if pd.notna(row.maintainability_score) and 0 <= row.maintainability_score <= 4:
        labels["Q_maint"] = row.maintainability_score
    if pd.notna(row.critical_defect) and row.critical_defect in (0, 1):
        labels["Q_critical"] = row.critical_defect
    if row[COMPREHENSION].isin([0, 1, 2]).all():
        labels["C"] = float(row[COMPREHENSION].sum())
    if (
        pd.notna(row.transfer_score) and 0 <= row.transfer_score <= 10
        and pd.notna(row.baseline_skill) and 0 <= row.baseline_skill <= 10
        and pd.notna(row.transfer_day) and 6 <= row.transfer_day <= 8
    ):
        labels["S"] = row.transfer_score - row.baseline_skill
    return labels


def score_sessions(sessions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    # В прежней форме не было оценки длительности для назначенного режима.
    if "estimated_assigned" not in sessions:
        sessions = sessions.assign(estimated_assigned=np.nan)
    require_columns(sessions, SESSION_COLUMNS, "Сессии")
    require_columns(events, EVENT_COLUMNS, "События")
    if sessions.empty:
        raise ValueError("Файл сессий пуст. Для B3 нужны собственные наблюдения.")
    if sessions[["session_id", "developer_id", "task_id"]].isna().any().any():
        raise ValueError("Необходимы идентификаторы сессии, разработчика и задачи.")
    if not sessions.session_id.is_unique:
        raise ValueError("Ожидается одна строка на session_id.")
    if not events.session_id.isin(sessions.session_id).all():
        raise ValueError("Обнаружено событие без соответствующей сессии.")
    if not sessions.status.isin(["complete", "timeout", "withdrawn"]).all():
        raise ValueError("Допустимые статусы сессии — complete, timeout, withdrawn.")

    grouped = {key: data for key, data in events.groupby("session_id")}
    labels = []
    for _, row in sessions.iterrows():
        trace = grouped.get(row.session_id, events.iloc[:0])
        labels.append({
            "session_id": row.session_id,
            **_time_labels(row, trace),
            **_outcome_labels(row),
        })
    return sessions.merge(pd.DataFrame(labels), on="session_id", validate="one_to_one")


def _fit_target(train, test, target):
    """Для каждого исхода учимся только на сессиях с измеренным значением."""
    observed = train[train[target].notna()]
    y = observed[target].to_numpy(float)
    if len(y) < 5:
        return np.full(len(test), np.nan), np.full(len(test), np.nan)
    binary = target == "Q_critical"
    baseline = np.full(len(test), y.mean() if binary else np.median(y))
    columns = [name for name in FEATURES if observed[name].notna().any()]
    if not columns or np.unique(y).size == 1:
        return baseline, baseline

    x_train, x_test = observed[columns], test[columns]
    if binary:
        values = probability(x_train, y, x_test, regularization=1.0)
    elif target in LIMITS:
        estimator = pipeline(HuberRegressor(alpha=0.1, max_iter=1_000))
        values = np.clip(estimator.fit(x_train, y).predict(x_test), *LIMITS[target])
    else:
        values = np.maximum(0, regress("log-Huber", x_train, y, x_test))
    return values, baseline


def _forecast_fold(train, test, fold):
    columns = ["session_id", "developer_id", "task_id", *OUTCOMES]
    result = test[columns + [f"phase_{name}" for name in PHASES]].copy()
    result["fold"] = fold
    for target in OUTCOMES:
        result[f"direct_{target}"], result[f"base_{target}"] = _fit_target(train, test, target)

    # Внутри каждой фазы отдельно моделируем работу и ожидание.
    for name in PHASES:
        active, _ = _fit_target(train, test, f"active_{name}")
        idle, _ = _fit_target(train, test, f"inactive_{name}")
        result[f"pred_active_{name}"] = active
        result[f"pred_phase_{name}"] = active + idle

    # Обычная сумма по столбцам заменила бы пропущенный прогноз фазы нулём.
    result["structured_T_total"] = sum(result[f"pred_phase_{p}"] for p in PHASES)
    result["structured_T_h"] = sum(result[f"pred_active_{p}"] for p in PHASES)
    result["structured_V"] = result.pred_active_review + result.pred_active_debug_fix
    result["phase_L1"] = sum(
        (result[f"phase_{p}"] - result[f"pred_phase_{p}"]).abs() for p in PHASES
    )
    return result


def validate_full(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Групповая проверка B3 с фиксированными алгоритмами и признаками до задачи."""
    data = labels.copy()
    data[FEATURES] = data[FEATURES].apply(pd.to_numeric, errors="raise")
    for name in PHASES:
        data[f"inactive_{name}"] = data[f"phase_{name}"] - data[f"active_{name}"]

    predictions = pd.concat([
        _forecast_fold(train, test, fold)
        for fold, (train, test) in enumerate(group_splits(data, "developer_id"))
    ], ignore_index=True)
    rows = []
    for target in OUTCOMES:
        columns = [f"base_{target}", f"direct_{target}"]
        if target in ("T_total", "T_h", "V"):
            columns.append(f"structured_{target}")
        # Во всех сравнениях одного исхода используем одни и те же сессии.
        shared = predictions[[target, *columns]].dropna()
        actual = shared[target]
        binary = target == "Q_critical"
        metric = brier_score_loss if binary else mean_absolute_error
        for column in columns:
            predicted = shared[column]
            has_auc = binary and actual.nunique() == 2 and not column.startswith("base")
            rows.append({
                "outcome": target, "model": column, "n": len(shared),
                "MAE_or_Brier": metric(actual, predicted) if len(shared) else np.nan,
                "ROC_AUC": roc_auc_score(actual, predicted) if has_auc else np.nan,
            })
    return pd.DataFrame(rows), predictions
