"""B1. Прогноз времени по двум наблюдаемым стадиям METR, в минутах."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, r2_score, roc_auc_score

from .evaluation import (
    INNER_FOLDS, cluster_interval, group_splits, probability, regress,
    require_columns, select_model,
)

INPUT_COLUMNS = (
    "wave", "task_id", "developer_key", "ai", "prior_experience", "estimated_ai",
    "estimated_no_ai", "initial_time", "post_review_time", "is_panel",
)
TOTAL_MODELS = ("median", "human", "calibrated-human", "log-Huber", "log-Ridge", "LAD", "GB", "RF")
REWORK_MODELS = ("median", "LAD", "GB", "log-Huber")
STRUCTURED_MODELS = (
    "share/human", "share/calibrated-human", "share/log-Huber", "share/LAD", "share/GB",
    "directV/human", "directV/log-Huber", "directV/LAD",
    "bottom/log-Huber", "bottom/LAD", "bottom/GB",
)
PRE_TASK = ["log_forecast", "log_no", "log_ratio", "prior_experience", "ai"]


def prepare_wave(raw: pd.DataFrame) -> pd.DataFrame:
    """Сохраняем измеренный ноль доработки. Пропуски и нулевая сумма исключаются."""
    require_columns(raw, INPUT_COLUMNS, "METR")
    valid = (
        raw.estimated_ai.gt(0) & raw.estimated_no_ai.gt(0)
        & raw.initial_time.ge(0) & raw.post_review_time.ge(0)
        & (raw.initial_time + raw.post_review_time).gt(0)
        & raw.ai.isin([0, 1]) & raw.developer_key.notna()
    )
    data = raw.loc[valid].copy().reset_index(drop=True)
    if data.task_id.duplicated().any() or data.task_id.isna().any():
        raise ValueError("В пределах волны каждая задача должна иметь уникальный ID.")
    data["U"] = data.initial_time
    data["V"] = data.post_review_time
    data["total"] = data.U + data.V
    data["forecast"] = np.where(data.ai.eq(1), data.estimated_ai, data.estimated_no_ai)
    data["log_forecast"] = np.log(data.forecast)
    data["log_no"] = np.log(data.estimated_no_ai)
    data["log_ratio"] = np.log(data.estimated_ai / data.estimated_no_ai)
    data["panel"] = data.is_panel.astype(int)
    # Доля доработки служит целью. Фактическое U доступно лишь после реализации.
    data["share"] = data.V / data.total
    data["log_initial"] = np.log1p(data.U)
    return data


def calibration_factor(train: pd.DataFrame) -> float:
    """Множитель для прогноза человека, минимизирующий абсолютную ошибку."""
    ratios = (train.total / train.forecast).to_numpy()
    weights = train.forecast.to_numpy()
    order = np.argsort(ratios)
    middle = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return ratios[order[middle]]


class TimeFold:
    """Одна обучающая и одна отложенная часть. Кэш живёт только внутри разбиения."""

    def __init__(self, train: pd.DataFrame, test: pd.DataFrame, features: list[str]):
        self.train = train
        self.test = test
        self.features = features
        self.online = features + ["log_initial"]
        self._predictions = {}

    def predict(self, model: str, target: str, *, after_initial=False) -> np.ndarray:
        key = (model, target, after_initial)
        if key not in self._predictions:
            inputs = self.online if after_initial else self.features
            values = regress(model, self.train[inputs], self.train[target], self.test[inputs])
            self._predictions[key] = np.maximum(values, 0)
        return self._predictions[key]

    def total(self, model: str) -> np.ndarray:
        forecast = self.test.forecast.to_numpy()
        if model == "human":
            return forecast
        if model == "calibrated-human":
            return forecast * calibration_factor(self.train)
        return self.predict(model, "total")

    def structured(self, model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Согласованный вариант A3 обеспечивает тождество T = U + V."""
        mode, algorithm = model.split("/")
        if mode == "bottom":
            initial = self.predict(algorithm, "U")
            rework = self.predict(algorithm, "V")
            return initial + rework, initial, rework

        total = self.total(algorithm)
        if mode == "share":
            rework = total * np.minimum(1, self.predict("Ridge", "share"))
        elif mode == "directV":
            rework = np.minimum(total, self.predict("log-Huber", "V"))
        else:
            raise ValueError(f"Неизвестный способ согласования {mode!r}.")
        return total, total - rework, rework

    def structured_loss(self, name: str) -> np.ndarray:
        total, initial, rework = self.structured(name)
        sum_error = np.abs(self.test.total.to_numpy() - total)
        phase_error = np.abs(self.test.U.to_numpy() - initial) + np.abs(self.test.V.to_numpy() - rework)
        return 0.5 * sum_error + 0.5 * phase_error

    def errors(self) -> dict[str, dict[str, np.ndarray]]:
        """Три критерия выбора. Только третий использует фактическое U."""
        return {
            "Direct": {
                name: np.abs(self.test.total.to_numpy() - self.total(name))
                for name in TOTAL_MODELS
            },
            "A1": {name: self.structured_loss(name) for name in STRUCTURED_MODELS},
            "V after initial": {
                name: np.abs(self.test.V.to_numpy() - self.predict(name, "V", after_initial=True))
                for name in REWORK_MODELS
            },
        }

    def forecasts(self, selected: dict[str, str], fold: int) -> pd.DataFrame:
        train, test = self.train, self.test
        result = test[["wave", "task_id", "developer_key"]].copy()
        result["fold"] = fold
        baseline = train.total.median()
        extra = min(baseline, train.V.median())
        human = test.forecast
        human_extra = human * train.share.median()
        predictions = {
            "actual": (test.total, test.U, test.V),
            "M0": (baseline, baseline - extra, extra),
            "Human": (human, human - human_extra, human_extra),
            "Direct": (
                self.total(selected["Direct"]),
                self.predict("log-Huber", "U"),
                self.predict("log-Huber", "V"),
            ),
            "A1": self.structured(selected["A1"]),
        }
        for name, values in predictions.items():
            for suffix, prediction in zip(("T", "U", "V"), values):
                result[f"{name}_{suffix}"] = prediction

        result["Landmark_M0_V"] = train.V.median()
        result["Landmark_A1_V"] = self.predict(selected["V after initial"], "V", after_initial=True)
        any_rework = train.V.gt(0)
        result["risk_M0"] = any_rework.mean()
        result["risk_pre"] = probability(train[self.features], any_rework, test[self.features])
        result["risk_online"] = probability(train[self.online], any_rework, test[self.online])
        return result


def choose_models(train: pd.DataFrame, features: list[str]) -> dict[str, str]:
    losses = [
        TimeFold(inner, valid, features).errors()
        for inner, valid in group_splits(train, "developer_key", INNER_FOLDS)
    ]
    return {module: select_model([fold[module] for fold in losses]) for module in losses[0]}


def summarize(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    metrics, intervals, rework = [], [], []
    for wave, data in predictions.groupby("wave"):
        for model in ("M0", "Human", "Direct", "A1"):
            total = data[f"{model}_T"]
            initial = data[f"{model}_U"]
            extra = data[f"{model}_V"]
            error = (data.actual_T - total).abs()
            err_u = (data.actual_U - initial).abs()
            err_v = (data.actual_V - extra).abs()
            metrics.append({
                "wave": wave, "model": model, "n": len(data),
                "MAE_T": error.mean(), "MedianAE_T": error.median(),
                "R2_log": r2_score(np.log1p(data.actual_T), np.log1p(total)),
                "MAE_U": err_u.mean(), "MAE_V": err_v.mean(),
                "phase_L1": (err_u + err_v).mean(),
                "coherence": (total - initial - extra).abs().mean(),
            })
            for base in ("M0", "Human"):
                if model == base:
                    continue
                gain = (data.actual_T - data[f"{base}_T"]).abs() - error
                intervals.append([wave, model, base, *cluster_interval(data.developer_key, gain)])

        for model in ("M0", "A1"):
            mae = (data.actual_V - data[f"Landmark_{model}_V"]).abs().mean()
            rework.append([wave, "V after initial", model, mae, np.nan, np.nan])
        labels = data.actual_V.gt(0)
        for model in ("M0", "pre", "online"):
            prob = data[f"risk_{model}"]
            auc = roc_auc_score(labels, prob) if model != "M0" and labels.nunique() == 2 else np.nan
            rework.append([wave, "risk", model, np.nan, brier_score_loss(labels, prob), auc])

    return {
        "time_metrics": pd.DataFrame(metrics),
        "time_bootstrap": pd.DataFrame(
            intervals, columns=["wave", "model", "baseline", "delta_MAE", "CI_low", "CI_high"]
        ),
        "rework_metrics": pd.DataFrame(
            rework, columns=["wave", "target", "model", "MAE_V", "Brier", "AUC"]
        ),
    }


def fixed_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    """Дополнительный расчёт. Срок задаёт человек, модель делит его между стадиями."""
    rows = []
    for wave, data in oof.groupby("wave"):
        err_u = (data.actual_U - data.fixed_U).abs()
        err_r = (data.actual_R - data.fixed_R).abs()
        rows.append({
            "wave": wave, "model": "share/human", "n": len(data),
            "MAE_T": (data.actual_T - data.fixed_T).abs().mean(),
            "MAE_U": err_u.mean(), "MAE_R": err_r.mean(), "phase_L1": (err_u + err_r).mean(),
            "max_abs_diff_human": (data.fixed_T - data.Human_T).abs().max(),
            "coherence": (data.fixed_T - data.fixed_U - data.fixed_R).abs().mean(),
        })
    return pd.DataFrame(rows)


def run_time(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    require_columns(raw, INPUT_COLUMNS, "METR")
    if raw.empty or raw.wave.isna().any():
        raise ValueError("Нет наблюдений METR или пропущена волна исследования.")
    predictions, selection, audit, fixed = [], [], [], []
    for wave, source in raw.groupby("wave"):
        data = prepare_wave(source)
        features = PRE_TASK + (["panel"] if wave.startswith("Late") else [])
        audit.append({
            "wave": wave, "n_source": len(source), "n_used": len(data),
            "developers": data.developer_key.nunique(), "missing_V": source.post_review_time.isna().sum(),
        })
        for fold, (train, test) in enumerate(group_splits(data, "developer_key")):
            chosen = choose_models(train, features)
            selection.extend([wave, fold, module, name] for module, name in chosen.items())
            model = TimeFold(train, test, features)
            results = model.forecasts(chosen, fold)
            predictions.append(results)

            # В METR столбец V из архивных файлов означает только доработку (R).
            columns = ["wave", "task_id", "developer_key", "fold", "actual_T", "actual_U",
                       "actual_V", "Human_T"]
            split = results[columns].rename(columns={"actual_V": "actual_R"})
            split["fixed_T"], split["fixed_U"], split["fixed_R"] = model.structured("share/human")
            fixed.append(split)

    oof = pd.concat(predictions, ignore_index=True)
    fixed_oof = pd.concat(fixed, ignore_index=True)
    return {
        "time_audit": pd.DataFrame(audit),
        "time_selection": pd.DataFrame(selection, columns=["wave", "fold", "module", "selected"]),
        "time_oof": oof,
        "time_fixed_oof": fixed_oof,
        "time_fixed_metrics": fixed_metrics(fixed_oof),
        **summarize(oof),
    }
