"""Разведочные расчёты на переходе к RQ2. Наблюдения METR и CUPS не склеиваются."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import LATE


def pilot_prediction(sample: pd.DataFrame) -> pd.DataFrame:
    """Две модели Ridge для Late. Это пилот из RQ1, его не следует путать с A3."""
    data = sample.loc[sample.wave.eq(LATE) & sample.estimated_ai.gt(0)].copy()
    data["log_est_no_ai"] = np.log(data.estimated_no_ai)
    data["log_ai_advantage"] = np.log(data.estimated_ai / data.estimated_no_ai)
    data["panel_numeric"] = data.is_panel.astype(int)
    groups = data.developer_id_raw
    cv = GroupKFold(n_splits=min(5, groups.nunique()))
    target = np.log(data.total_time)
    baseline = ["log_est_no_ai"]
    extended = baseline + ["log_ai_advantage", "prior_experience", "ai", "panel_numeric"]
    rows = []
    for name, features in [
        ("Baseline: task estimate", baseline),
        ("Extended: Developer + Task + AI", extended),
    ]:
        # Медиана и масштабы оцениваются только на обучающих разработчиках.
        estimator = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
        prediction = cross_val_predict(estimator, data[features], target, groups=groups, cv=cv)
        minutes = np.exp(prediction)
        rows.append({
            "model": name, "n_tasks": len(data), "n_developers": groups.nunique(),
            "MAE_minutes": mean_absolute_error(data.total_time, minutes),
            "MedianAE_minutes": median_absolute_error(data.total_time, minutes),
            "R2_log_time": r2_score(target, prediction),
        })
    return pd.DataFrame(rows)


def cups_analysis(profiles: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Пересчитать аудит и кластеризацию по сохранённым агрегатам CUPS."""
    values = profiles.filter(regex=r"_(rate|share)$").apply(pd.to_numeric)
    if values.empty or len(values) < 6:
        raise ValueError("Для анализа CUPS нужны показатели rate/share и минимум 6 профилей")
    audit = pd.DataFrame({
        "mean": values.mean(), "std": values.std(), "nonzero_n": values.fillna(0).ne(0).sum(),
        "unique_n": values.nunique(), "variable": values.std().gt(1e-12),
    }).rename_axis("feature").reset_index()

    # reject_rate = 1 − accept_rate. Удвоение одного признака изменило бы расстояния.
    features = audit.loc[audit.variable & audit.feature.ne("reject_rate"), "feature"].tolist()
    matrix = values[features].fillna(values[features].median())
    if len(matrix.drop_duplicates()) < 3:
        raise ValueError("В CUPS недостаточно различных наблюдений для сравнения k=2 и k=3")
    x = StandardScaler().fit_transform(matrix)
    scores = {}
    labels = {}
    with threadpool_limits(limits=1):
        for k in (2, 3):
            labels[k] = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(x)
            scores[k] = silhouette_score(x, labels[k])

    best = max(scores, key=scores.get)
    assigned = profiles.assign(exploratory_cluster_v31=labels[best])
    clusters = assigned.groupby("exploratory_cluster_v31")
    means = clusters[features].mean().round(3).assign(n=clusters.size()).reset_index()
    return {
        "cups_feature_audit": audit,
        "cups_interaction_profiles_v31": assigned,
        "cups_cluster_summary_v31": means,
        "cups_silhouette": pd.DataFrame({
            "k": list(scores), "silhouette": list(scores.values()),
            "selected": [k == best for k in scores],
        }),
    }
