"""Чтение двух независимых выборок и запись результатов RQ2."""

from importlib.metadata import version
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .a3 import component_table, validate_sessions
from .learning import check_projection, run_learning
from .metr import run_time
from .plots import make_figures
from .sessions import score_sessions, validate_full

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "data" / "rq2"
OUTPUT = ROOT / "results" / "rq2"


def analyze(
    data_dir: Path = INPUT, *, original_bassner: Path | None = None, joint_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Воспроизвести B1 и B2. B3 запускается только при явно указанном каталоге."""
    metr = pd.read_csv(data_dir / "metr_input.csv")
    learning = pd.read_csv(data_dir / "bassner_projection.csv", dtype={"tutor_group": str})
    if original_bassner is not None:
        check_projection(pd.read_csv(original_bassner), learning)

    # Много коротких обучений на небольших данных. Лишние потоки замедляют расчёт.
    with threadpool_limits(limits=1):
        tables = run_time(metr)
        tables.update(run_learning(learning))
        if joint_dir is not None:
            session_ids = {"session_id": str, "task_id": str, "developer_id": str}
            sessions = pd.read_csv(joint_dir / "joint_sessions.csv", dtype=session_ids)
            events = pd.read_csv(joint_dir / "joint_events.csv", dtype={"session_id": str})
            labels = score_sessions(sessions, events)
            metrics, predictions = validate_full(labels)
            fixed_metrics, fixed_predictions = validate_sessions(labels)
            tables.update(joint_a3_metrics=fixed_metrics, joint_a3_oof=fixed_predictions)
            tables.update(joint_scored=labels, joint_model_metrics=metrics, joint_oof=predictions)
        tables["a3_components"] = component_table(tables)
    return tables


def save_results(tables: dict[str, pd.DataFrame], output_dir: Path = OUTPUT, *, plots=True):
    directory = output_dir / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    packages = ("numpy", "pandas", "scikit-learn", "matplotlib", "scipy", "threadpoolctl")
    versions = [f"{name}=={version(name)}" for name in packages]
    (directory / "environment.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")
    if plots:
        make_figures(tables, output_dir / "figures")


def compare_reference(tables: dict[str, pd.DataFrame], reference_dir: Path) -> int:
    """Проверить все поля каждого эталонного CSV, включая прогнозы отдельных задач."""
    files = sorted(reference_dir.glob("*.csv"))
    if not files:
        raise ValueError(f"Нет таблиц для сверки в {reference_dir}.")
    for path in files:
        if path.stem not in tables:
            raise ValueError(f"Нет пересчитанной таблицы {path.name}.")
        expected = pd.read_csv(path, dtype={"tutor_group": str})
        pd.testing.assert_frame_equal(
            tables[path.stem], expected, check_exact=False, rtol=1e-8, atol=1e-8, obj=path.name
        )
    return len(files)
