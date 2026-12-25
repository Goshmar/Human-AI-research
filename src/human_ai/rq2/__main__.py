"""Запуск из корня репозитория с PYTHONPATH=src python -m human_ai.rq2."""

import argparse
from pathlib import Path

from .pipeline import INPUT, OUTPUT, ROOT, analyze, compare_reference, save_results


def main():
    parser = argparse.ArgumentParser(description="RQ2. Прогноз времени, доработки и учебных результатов")
    parser.add_argument("--data-dir", type=Path, default=INPUT, help="Папка с входными CSV")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="Куда записать результаты")
    parser.add_argument("--no-plots", action="store_true", help="Сохранить только таблицы")
    parser.add_argument("--check", action="store_true", help="Сравнить B1 и B2 с результатами из архива")
    parser.add_argument("--original-bassner", type=Path, help="Локальный cleaned_data.csv v6 для сверки")
    parser.add_argument("--joint-dir", type=Path, help="Папка собственных сессий и событий для B3")
    args = parser.parse_args()
    tables = analyze(args.data_dir, original_bassner=args.original_bassner, joint_dir=args.joint_dir)
    if args.check:
        count = compare_reference(tables, ROOT / "reference" / "rq2" / "tables")
        print(f"С исходными расчётами совпали все таблицы ({count}).")
    save_results(tables, args.output_dir, plots=not args.no_plots)
    for name in ("time_audit", "time_metrics", "a3_components", "joint_model_metrics", "joint_a3_metrics"):
        if name in tables:
            print(tables[name].round(3).to_string(index=False))
    if args.original_bassner is None:
        print("Использована локальная проекция Bassner без сверки с исходным CSV.")
    if args.joint_dir is None:
        print("B3 пропущен. Собственные сессии не переданы.")
    print(f"Сохранено таблиц: {len(tables)}. Результаты в {args.output_dir}")


if __name__ == "__main__":
    main()
