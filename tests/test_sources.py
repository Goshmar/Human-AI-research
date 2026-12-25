"""Ошибки разметки и связи источников не должны проходить незаметно."""

from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from human_ai.checks import ROOT, check_metr_input
from human_ai.rq1.data import load_tasks
from human_ai.sources import cups, prompts

DATA = ROOT / "data/auxiliary"


class SourceTests(unittest.TestCase):
    def test_checked_shares(self):
        events = pd.read_csv(DATA / "cups_events.csv")
        profiles = cups.summarize(events)
        self.assertEqual((len(events), len(profiles)), (3490, 21))
        np.testing.assert_allclose(profiles.accept_rate + profiles.reject_rate, 1.0)
        shares = profiles[list(cups.LABELS)]
        self.assertTrue(shares.sum(axis=1).le(1 + 1e-10).all())
        self.assertTrue(shares.mean().gt(0).all())

    def test_bad_labels_are_detected(self):
        events = pd.read_csv(DATA / "cups_events.csv")
        events.loc[events.LabeledState == cups.LABELS["ai_edit_share"], "LabeledState"] = "old"
        with self.assertRaisesRegex(ValueError, "метки"):
            cups.summarize(events)

    def test_reject_unverified_input(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.pkl"
            path.write_bytes(b"not a CUPS dataset")
            with self.assertRaisesRegex(ValueError, "проверенной версии"):
                cups.load_events(path)

    def test_prompt_ids_match_table_one(self):
        rows = prompts.annotate(pd.read_csv(DATA / "prompt_flags.csv"))
        self.assertEqual(rows.task_id.nunique(), 221)
        first = rows[rows.task_id == rows.task_id.iloc[0]].set_index("variation_id")
        for label, bits in {"P1": "00111", "P7": "00001", "P8": "00000",
                            "P25": "11111", "P32": "11000"}.items():
            flags = first.loc[label, prompts.FLAGS].astype(int)
            self.assertEqual("".join(flags.astype(str)), bits)

    def test_repeated_and_incomplete_prompt_design(self):
        flags = pd.read_csv(DATA / "prompt_flags.csv")
        with self.assertRaisesRegex(ValueError, "повторяется"):
            prompts.annotate(pd.concat([flags, flags.head(1)]))
        with self.assertRaisesRegex(ValueError, "32"):
            prompts.annotate(flags.iloc[1:])

    def test_metr_link_by_wave_and_task(self):
        tasks = load_tasks(ROOT / "data/rq1", False)
        check_metr_input(tasks.iloc[::-1])
        with self.assertRaisesRegex(ValueError, "повторяется"):
            check_metr_input(pd.concat([tasks, tasks.head(1)]))
