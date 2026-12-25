"""Общие правила проверки прогнозов RQ2 на отложенных группах."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3
BOOTSTRAP_SAMPLES = 5_000


def require_columns(data: pd.DataFrame, required, label: str) -> None:
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"{label}. Отсутствуют поля {', '.join(missing)}.")


def group_splits(
    data: pd.DataFrame, group: str, n_splits: int = OUTER_FOLDS
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Сессии одного разработчика или учебной группы остаются вместе."""
    ids = data[group]
    if ids.isna().any() or ids.nunique() < n_splits:
        raise ValueError(f"Для {group} нужно не менее {n_splits} групп без пустых ID.")
    for train, test in GroupKFold(n_splits).split(data, groups=ids):
        yield data.iloc[train], data.iloc[test]


def select_model(losses: list[dict[str, np.ndarray]]) -> str:
    """Каждое наблюдение имеет вес 1, даже если размеры групп различаются."""
    mean_loss = {
        name: np.concatenate([fold[name] for fold in losses]).mean()
        for name in losses[0]
    }
    # При совпадении точности порядок кандидатов определяет победителя.
    return min(mean_loss, key=mean_loss.get)


def cluster_interval(groups, gain) -> tuple[float, float, float]:
    """Разность ошибок на фиксированных прогнозах, выборка целых групп с возвратом."""
    sample = pd.DataFrame({"group": np.asarray(groups), "gain": np.asarray(gain)})
    by_group = sample.groupby("group")["gain"].agg(["sum", "count"])
    size = len(by_group)
    draws = np.random.default_rng(SEED).integers(size, size=(BOOTSTRAP_SAMPLES, size))
    sums = by_group["sum"].to_numpy()[draws].sum(axis=1)
    counts = by_group["count"].to_numpy()[draws].sum(axis=1)
    low, high = np.quantile(sums / counts, [0.025, 0.975])
    return sample["gain"].mean(), low, high


def _estimator(name: str):
    if name == "log-Huber":
        return HuberRegressor(alpha=0.1, max_iter=1_000)
    if name in ("Ridge", "log-Ridge"):
        return Ridge(alpha=10)
    if name == "LAD":
        return QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs")
    if name == "GB":
        return GradientBoostingRegressor(
            loss="quantile", alpha=0.5, n_estimators=50, max_depth=2,
            min_samples_leaf=15, learning_rate=0.05, random_state=SEED,
        )
    if name == "RF":
        return RandomForestRegressor(
            n_estimators=50, min_samples_leaf=12, max_features=0.8,
            random_state=SEED, n_jobs=1,
        )
    raise ValueError(f"Неизвестная модель {name!r}.")


def pipeline(model):
    """Медианы, индикаторы пропусков и масштаб обучаются на текущей подвыборке."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), model
    )


def regress(name: str, train: pd.DataFrame, target, test: pd.DataFrame) -> np.ndarray:
    y = np.asarray(target, dtype=float)
    if name == "median" or np.ptp(y) == 0:
        return np.full(len(test), np.median(y))
    log_scale = name.startswith("log-")
    model = pipeline(_estimator(name)).fit(train, np.log1p(y) if log_scale else y)
    values = model.predict(test)
    return np.expm1(np.clip(values, -30, 30)) if log_scale else values


def probability(train, target, test, *, regularization: float = 0.3) -> np.ndarray:
    """Вероятность единицы. При единственном классе возвращаем его частоту."""
    y = np.asarray(target, dtype=int)
    if np.unique(y).size == 1:
        return np.full(len(test), y.mean())
    model = pipeline(LogisticRegression(C=regularization, max_iter=1_000))
    return model.fit(train, y).predict_proba(test)[:, 1]
