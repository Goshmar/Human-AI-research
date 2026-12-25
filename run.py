"""Запуск исследования из распакованного архива. Справка: python run.py -h."""

import argparse
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from human_ai.checks import check_rq1
from human_ai.rq1 import pipeline as rq1
from human_ai.rq2 import pipeline as rq2
from human_ai.sources import cups, prompts


def run_sources(destination: Path) -> None:
    """Пересчитать две вспомогательные таблицы без загрузки полных данных."""
    data = ROOT / "data/auxiliary"
    profiles = cups.summarize(pd.read_csv(data / "cups_events.csv"))
    design = prompts.annotate(pd.read_csv(data / "prompt_flags.csv"))
    prompts.export(design, destination, full=False)
    profiles.to_csv(destination / "cups_profiles_checked.csv", index=False)
    print(f"CUPS — {len(profiles)} сессия. CodePromptEval — {len(design)} строк.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=["all", "rq1", "rq2", "sources", "demo", "test"],
                        default="all", help="По умолчанию запускаются RQ1, RQ2 и источники")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results",
                        help="Общий каталог для результатов")
    parser.add_argument("--check", action="store_true", help="Сверить RQ1 и RQ2 с архивными CSV")
    parser.add_argument("--no-plots", action="store_true", help="Пропустить построение графиков")
    args = parser.parse_args()

    if args.stage == "demo":
        from examples.activity import show_activity

        show_activity()
        return

    if args.stage == "test":
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)

    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT / "reference") or output.is_relative_to(ROOT / "data"):
        parser.error("Выберите каталог результатов вне data и reference.")

    if args.stage in ("all", "rq1"):
        tables = rq1.analyze()
        rq1.save_results(tables, output / "rq1", plots=not args.no_plots)
        print(tables["A1_AI_time_effect"].round(2).to_string(index=False))
        if args.check:
            count = check_rq1(output / "rq1")
            print(f"RQ1. Проверены архивные таблицы ({count}) и все строки входа METR для RQ2.")

    if args.stage in ("all", "rq2"):
        tables = rq2.analyze()
        rq2.save_results(tables, output / "rq2", plots=not args.no_plots)
        print("A3 с подбором обозначена A1 для совместимости с архивом.")
        print(tables["time_metrics"].round(3).to_string(index=False))
        print("Режим с сохранением оценки разработчика")
        print(tables["time_fixed_metrics"].round(3).to_string(index=False))
        print("Правила для компонентов A3")
        print(tables["a3_components"].round(3).to_string(index=False, na_rep="нет оценки"))
        if args.check:
            count = rq2.compare_reference(tables, ROOT / "reference/rq2/tables")
            if count != 11:
                raise ValueError("Для сверки RQ2 нужны 11 исходных таблиц.")
            print(f"RQ2. Подтверждены все {count} таблиц на локальных данных B1 и B2.")

    if args.stage in ("all", "sources"):
        run_sources(output / "auxiliary")
    print(f"Результаты записаны в {output}")


if __name__ == "__main__":
    main()
