"""Восстановление 32 конфигураций CodePromptEval по таблице I Khojah et al."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .download import read_source

URL = "https://raw.githubusercontent.com/icetlab/CodePromptEval/main/CodePromptEval/CodePromptEval.csv"
DIGEST = "5158467570a1bb977862f1cbda27a9e4c01099ec390c8a74ddf55f21f06f3c50"
FLAGS = ["is_few_shot", "is_chain_of_thought", "is_persona", "is_packages", "is_signature"]
DESIGN = ["task_id", "is_zero_shot", *FLAGS]


def annotate(frame: pd.DataFrame) -> pd.DataFrame:
    """ID определяется пятью флагами. Столбец packages хранит список библиотек."""
    flags = frame[DESIGN[1:]]
    if not flags.isin([True, False]).all().all():
        raise ValueError("Флаги должны быть логическими величинами без пропусков.")
    if (frame.is_zero_shot == frame.is_few_shot).any():
        raise ValueError("Ровно один из режимов zero-shot и few-shot должен быть активен.")
    if frame.task_id.isna().any():
        raise ValueError("Отсутствует идентификатор задачи.")

    # В таблице I few-shot и CoT добавляются по блокам из 16 и 8 строк.
    # В каждом блоке три последних признака идут от 111 к 000.
    flag = flags.astype(int)
    number = (
        1 + 16 * flag.is_few_shot + 8 * flag.is_chain_of_thought
        + 4 * (1 - flag.is_persona) + 2 * (1 - flag.is_packages) + (1 - flag.is_signature)
    )
    result = frame.copy()
    result["variation_id"] = "P" + number.astype(str)
    if result.duplicated(["task_id", "variation_id"]).any():
        raise ValueError("Пара задача и вариант повторяется.")
    if result.empty or not result.groupby("task_id").size().eq(32).all():
        raise ValueError("Для каждой задачи должно быть ровно 32 варианта.")
    return result


def export(frame: pd.DataFrame, directory: Path, *, full: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    design = frame[DESIGN + ["variation_id"]]
    design.to_csv(directory / "prompt_design.csv", index=False)
    combinations = design.drop(columns="task_id").drop_duplicates().copy()
    combinations["tasks"] = design.task_id.nunique()
    combinations.sort_values("variation_id", key=lambda s: s.str[1:].astype(int)).to_csv(
        directory / "prompt_variants.csv", index=False
    )
    if full:
        path = directory / "CodePromptEval.csv"
        frame.to_csv(path, index=False)
        with ZipFile(path.with_suffix(".zip"), "w", compression=ZIP_DEFLATED) as archive:
            archive.write(path, arcname=path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true", help="Получить полный CSV из GitHub")
    source.add_argument("--csv", type=Path, help="Проверенная копия CodePromptEval.csv")
    parser.add_argument("--design", type=Path, default=Path("data/auxiliary/prompt_flags.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/auxiliary"))
    args = parser.parse_args()

    full = args.download or args.csv is not None
    source_csv = BytesIO(read_source(args.csv, URL, DIGEST)) if full else args.design
    data = annotate(pd.read_csv(source_csv, keep_default_na=False))
    export(data, args.output_dir, full=full)
    print(f"CodePromptEval. Задач {data.task_id.nunique()}, записей {len(data)}.")


if __name__ == "__main__":
    main()
