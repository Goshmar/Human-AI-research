"""Запуск из корня репозитория: PYTHONPATH=src python -m human_ai.rq1."""

import argparse
from pathlib import Path

from .pipeline import INPUT, OUTPUT, analyze, save_results


def main():
    parser = argparse.ArgumentParser(description="RQ1. Длительность задач и доработка кода")
    parser.add_argument("--data-dir", type=Path, default=INPUT, help="Папка с входными CSV")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="Куда записать результаты")
    parser.add_argument("--raw", action="store_true", help="Прочитать data_complete.csv и data.csv")
    parser.add_argument("--no-plots", action="store_true", help="Сохранить только таблицы")
    args = parser.parse_args()
    tables = analyze(args.data_dir, raw=args.raw)
    save_results(tables, args.output_dir, plots=not args.no_plots)
    print(tables["A1_AI_time_effect"].round(2).to_string(index=False))
    print(f"Сохранено таблиц: {len(tables)}. Результаты в {args.output_dir}")


if __name__ == "__main__":
    main()
