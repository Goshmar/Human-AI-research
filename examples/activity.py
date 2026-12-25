"""Учебный пример измерения A2 на одной вымышленной сессии с известным результатом."""

import pandas as pd

from human_ai.rq2.sessions import EVENT_COLUMNS, SESSION_COLUMNS, score_sessions


def example_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Суммарно 60 мин, из них 15 мин разработчик ждёт ответа ИИ."""
    session = {
        "session_id": "demo", "developer_id": "demo-only", "task_id": "synthetic",
        "status": "complete", "duration_min": 60, "deadline_min": 90,
        "estimated_assigned": 60, "ai_condition": 1, "baseline_skill": 6,
        "n_tests": 10, "n_passed": 9, "maintainability_score": 3, "critical_defect": 0,
        "C_explain": 2, "C_predict": 1, "C_locate": 2, "C_modify": 1, "C_debug": 2,
    }
    events = [
        ("demo", 0, 8, "understand", 1),
        ("demo", 8, 15, "specify", 1),
        ("demo", 15, 30, "generate_wait", 0),
        ("demo", 30, 42, "review", 1),
        ("demo", 42, 50, "debug_fix", 1),
        ("demo", 50, 60, "integrate", 1),
    ]
    return pd.DataFrame([session], columns=SESSION_COLUMNS), pd.DataFrame(events, columns=EVENT_COLUMNS)


def show_activity() -> None:
    sessions, events = example_data()
    scores = score_sessions(sessions, events).iloc[0]
    print("Условный пример разметки RQ3. Это измерение после задачи, а не прогноз.")
    print(events.to_string(index=False))
    print(f"Общее время {scores.T_total:g} мин, активное время {scores.T_h:g} мин.")
    print(f"Из активного времени на проверку и доработку ушло {scores.V:g} мин.")
    print(f"Пройдено тестов {scores.Q_func:.0%}. Понимание {scores.C:g} из 10.")
    print("Для оценки переноса навыка пока нет повторного измерения.")


if __name__ == "__main__":
    show_activity()
