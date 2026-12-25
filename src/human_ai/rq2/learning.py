"""B2. Функциональный результат, понимание и краткосрочный прирост знаний."""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .evaluation import (
    INNER_FOLDS, cluster_interval, group_splits, regress, require_columns, select_model,
)

INPUT_COLUMNS = ("source_line", "tutor_group", "condition", "pre", "post", "comprehension", "exercise_score")
FEATURES = ["pre", "pre2", "I", "G"]
SCALES = {"Q": (0, 100), "C": (0, 3), "S": (-6, 6)}
MEDIAN_KEYS = {
    "condition-median": ["condition"],
    "pre-median": ["pre"],
    "pre+condition-median": ["pre", "condition"],
}
MIN_GROUP_SIZE = 5
CANDIDATES = ["median", *MEDIAN_KEYS, "Ridge", "LAD", "GB", "RF"]
BASELINES = ["median", "condition-median", "pre-median"]


def check_projection(original: pd.DataFrame, projection: pd.DataFrame) -> None:
    """Сверка с локальной копией cleaned_data.csv v6 по номеру строки."""
    expected = pd.DataFrame({
        "source_line": np.arange(1, len(original) + 1),
        "tutor_group": original.tutor_group.astype(str).str.replace(r"^G", "", regex=True),
        "condition": original.experiment_group.map({"NOAI": "N", "IRIS": "I", "CHATGPT": "G"}),
        "pre": original["pre-know-total"],
        "post": original["post-know-total"],
        "comprehension": original["post-coding-gap-total"],
        "exercise_score": original["exercise_score_artemis"],
    })
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True), projection.reset_index(drop=True),
        check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-8,
    )


def prepare_learning(raw: pd.DataFrame) -> pd.DataFrame:
    require_columns(raw, INPUT_COLUMNS, "Bassner")
    if not raw.source_line.is_unique or raw.source_line.isna().any():
        raise ValueError("Нужен уникальный номер исходной строки source_line.")
    if not raw.condition.isin(["N", "I", "G"]).all():
        raise ValueError("В condition допустимы N, I, G.")
    for name, maximum in {"pre": 6, "post": 6, "comprehension": 3, "exercise_score": 100}.items():
        if not raw[name].between(0, maximum).all():
            raise ValueError(f"{name} должен быть в диапазоне от 0 до {maximum}.")
    # Неизвестные группы нельзя распределить по частям выборки без риска пересечения.
    known = raw.tutor_group.notna() & ~raw.tutor_group.isin(["--", ""])
    data = raw.loc[known].copy().reset_index(drop=True)
    data["Q"] = data.exercise_score
    data["C"] = data.comprehension
    data["S"] = data.post - data.pre
    data["I"] = data.condition.eq("I").astype(int)
    data["G"] = data.condition.eq("G").astype(int)
    data["pre2"] = data.pre ** 2
    return data


def group_median(train, test, target, keys):
    """Малые или не встречавшиеся группы получают медиану всей обучающей части."""
    lookup = train.groupby(keys)[target].agg(["median", "size"])
    eligible = lookup.loc[lookup["size"].ge(MIN_GROUP_SIZE), "median"]
    matched = test[keys].join(eligible, on=keys, how="left", validate="many_to_one")
    return matched["median"].fillna(train[target].median()).to_numpy()


def predict(name: str, train: pd.DataFrame, test: pd.DataFrame, target: str) -> np.ndarray:
    if name == "median":
        prediction = np.full(len(test), train[target].median())
    elif name == "no-change" and target == "S":
        prediction = np.zeros(len(test))
    elif name in MEDIAN_KEYS:
        prediction = group_median(train, test, target, MEDIAN_KEYS[name])
    else:
        # Для S регрессия предсказывает итоговый балл. Исходный уже известен.
        y = train["post" if target == "S" else target]
        prediction = regress(name, train[FEATURES], y, test[FEATURES])
        if target == "S":
            prediction -= test.pre.to_numpy()

    prediction = np.clip(prediction, *SCALES[target])
    if target == "S":
        # Любой прогноз должен допускать итоговый балл в диапазоне 0–6.
        pre = test.pre.to_numpy()
        prediction = np.clip(prediction, -pre, 6 - pre)
    return prediction


def choose_model(train: pd.DataFrame, target: str) -> str:
    names = CANDIDATES + (["no-change"] if target == "S" else [])
    losses = []
    for inner, valid in group_splits(train, "tutor_group", INNER_FOLDS):
        actual = valid[target].to_numpy()
        losses.append({
            name: np.abs(actual - predict(name, inner, valid, target))
            for name in names
        })
    return select_model(losses)


def summarize(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    metrics, intervals, fixed = [], [], []
    for (target, model), data in predictions.groupby(["target", "model"]):
        metrics.append({
            "target": target, "model": model, "n": len(data),
            "MAE": (data.actual - data.prediction).abs().mean(),
            "R2": r2_score(data.actual, data.prediction),
        })

    for target, data in predictions.groupby("target"):
        errors = data.assign(error=(data.actual - data.prediction).abs()).pivot(
            index=["source_line", "tutor_group"], columns="model", values="error"
        ).reset_index()
        for base in BASELINES + (["no-change"] if target == "S" else []):
            gain = errors[base] - errors.Selected
            intervals.append([target, base, *cluster_interval(errors.tutor_group, gain)])
        for model in ("condition-median", "pre-median"):
            gain = errors["median"] - errors[model]
            fixed.append([target, model, *cluster_interval(errors.tutor_group, gain)])

    return {
        "learning_metrics": pd.DataFrame(metrics),
        "learning_bootstrap": pd.DataFrame(
            intervals, columns=["target", "baseline", "delta_MAE", "CI_low", "CI_high"]
        ),
        "learning_fixed_bootstrap": pd.DataFrame(
            fixed, columns=["target", "model", "delta_vs_M0", "CI_low", "CI_high"]
        ),
    }


def run_learning(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    data = prepare_learning(raw)
    predictions, selection = [], []
    for target in SCALES:
        names = BASELINES + ["Selected"] + (["no-change"] if target == "S" else [])
        for fold, (train, test) in enumerate(group_splits(data, "tutor_group")):
            chosen = choose_model(train, target)
            selection.append([target, fold, chosen])
            for name in names:
                algorithm = chosen if name == "Selected" else name
                predictions.append(pd.DataFrame({
                    "target": target, "model": name, "source_line": test.source_line,
                    "tutor_group": test.tutor_group, "fold": fold,
                    "actual": test[target], "prediction": predict(algorithm, train, test, target),
                }))

    oof = pd.concat(predictions, ignore_index=True)
    return {
        "learning_selection": pd.DataFrame(selection, columns=["target", "fold", "selected"]),
        "learning_oof": oof,
        **summarize(oof),
    }
