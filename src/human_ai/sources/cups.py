"""Экспорт CUPS и проверка долей времени по реальным меткам событий."""

import argparse
from io import BytesIO
from pathlib import Path

import pandas as pd

from .download import read_source

URL = (
    "https://raw.githubusercontent.com/microsoft/coderec_programming_states/"
    "main/data/data_labeled_study.pkl"
)
DIGEST = "dca772b590bc2d3e68a2b609cb3fd14821fd40a792332dbae0c953d28bffb2a3"
COLUMNS = ["session_id", "UserId", "StateName", "LabeledState", "TimeSpentInState"]
LABELS = {
    "verification_share": "Thinking/Verifying Suggestion (A)",
    "prompting_share": "Prompt Crafting (V)",
    "testing_share": "Debugging/Testing Code (H)",
    "manual_coding_share": "Writing New Functionality (Z)",
    "ai_edit_share": "Editing Last Suggestion (X)",
    "waiting_share": "Waiting For Suggestion (G)",
}


def load_events(path: Path | None) -> pd.DataFrame:
    """Файл pickle читаем только после проверки фиксированной версии."""
    verified = read_source(path, URL, DIGEST)
    sessions = pd.read_pickle(BytesIO(verified))
    if not isinstance(sessions, list) or not sessions:
        raise ValueError("CUPS должен содержать список сессий.")
    return pd.concat(
        [frame.assign(session_id=i) for i, frame in enumerate(sessions)],
        ignore_index=True,
    )


def summarize(events: pd.DataFrame) -> pd.DataFrame:
    """Доля принятых решений считается по событиям, остальные доли по времени."""
    data = events[COLUMNS].copy()
    data["TimeSpentInState"] = pd.to_numeric(data.TimeSpentInState)
    if data.isna().any().any() or (data.TimeSpentInState < 0).any():
        raise ValueError("Обнаружены пропуски или отрицательное время.")
    missing = set(LABELS.values()) - set(data.LabeledState)
    if missing:
        raise ValueError(f"Проверьте словарь CUPS. Не найдены метки {sorted(missing)}")

    rows = []
    for session_id, session in data.groupby("session_id"):
        if session.UserId.nunique() != 1:
            raise ValueError(f"Сессия {session_id} содержит несколько участников.")
        decisions = session.StateName[session.StateName.isin(["Accepted", "Rejected"])]
        duration = session.groupby("LabeledState").TimeSpentInState.sum()
        if duration.sum() <= 0:
            raise ValueError(f"У сессии {session_id} нет положительного времени.")
        shares = duration / duration.sum()
        row = {
            "session_id": session_id,
            "developer_id": session.UserId.iloc[0],
            "accept_rate": decisions.eq("Accepted").mean(),
            "reject_rate": decisions.eq("Rejected").mean(),
        }
        row.update({column: shares.get(label, 0.0) for column, label in LABELS.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true", help="Скачать исходный файл Microsoft")
    source.add_argument("--pickle", type=Path, help="Проверенная копия data_labeled_study.pkl")
    parser.add_argument("--events", type=Path, default=Path("data/auxiliary/cups_events.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/auxiliary"))
    args = parser.parse_args()

    raw = args.download or args.pickle is not None
    events = load_events(args.pickle) if raw else pd.read_csv(args.events)
    profiles = summarize(events)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if raw:
        events.to_csv(args.output_dir / "cups_events_full.csv", index=False)
        events[COLUMNS].to_csv(args.output_dir / "cups_events.csv", index=False)
    profiles.to_csv(args.output_dir / "cups_profiles_checked.csv", index=False)
    print(f"CUPS. Сессий {len(profiles)}, событий {len(events)}.")


if __name__ == "__main__":
    main()
