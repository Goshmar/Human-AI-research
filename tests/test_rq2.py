"""Контроль воспроизводимости B1/B2 и проверка правил разметки B3."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from human_ai.rq2.evaluation import cluster_interval
from human_ai.rq2.learning import check_projection, group_median, predict
from human_ai.rq2.metr import PRE_TASK, calibration_factor
from human_ai.rq2.pipeline import INPUT, ROOT, analyze, compare_reference, save_results
from human_ai.rq2.sessions import EVENT_COLUMNS, SESSION_COLUMNS, score_sessions, validate_full


class TestResearchResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = analyze()

    def test_archive(self):
        reference = ROOT / "reference" / "rq2" / "tables"
        self.assertEqual(compare_reference(self.tables, reference), 11)
        with TemporaryDirectory() as temp:
            save_results(self.tables, Path(temp), plots=False)
            self.assertEqual(len(list((Path(temp) / "tables").glob("*.csv"))), 11)

    def test_projection_from_rq1(self):
        expected = pd.read_csv(ROOT / "reference/rq1/derived/output/metr_tasks_harmonized.csv")
        actual = pd.read_csv(INPUT / "metr_input.csv")
        pd.testing.assert_frame_equal(actual, expected[actual.columns])

    def test_metr_samples(self):
        audit = self.tables["time_audit"].set_index("wave")
        self.assertEqual(audit.n_used.to_dict(), {"Early-2025": 230, "Late-2025": 827})
        self.assertEqual(audit.missing_V.sum(), 16)
        oof = self.tables["time_oof"]
        self.assertFalse(oof.duplicated(["wave", "task_id"]).any())
        self.assertTrue(oof.actual_V.eq(0).any())
        self.assertTrue(oof.actual_T.gt(0).all())
        self.assertNotIn("log_initial", PRE_TASK)
        self.assertTrue(oof.groupby(["wave", "developer_key"]).fold.nunique().eq(1).all())

    def test_coherence(self):
        oof = self.tables["time_oof"]
        for model in ["M0", "Human", "A1"]:
            self.assertTrue((oof[[f"{model}_U", f"{model}_V"]] >= 0).all().all())
            np.testing.assert_allclose(oof[f"{model}_T"], oof[f"{model}_U"] + oof[f"{model}_V"])

    def test_learning_samples(self):
        predictions = self.tables["learning_oof"]
        self.assertEqual(predictions.tutor_group.nunique(), 32)
        self.assertTrue(predictions.groupby("tutor_group").fold.nunique().eq(1).all())
        self.assertTrue(predictions.groupby(["target", "model"]).source_line.nunique().eq(278).all())
        self.assertFalse(predictions.duplicated(["target", "model", "source_line"]).any())


class TestMethods(unittest.TestCase):
    def test_weighted_median(self):
        training = pd.DataFrame({"forecast": [1, 30, 1], "total": [2, 90, 1]})
        self.assertEqual(calibration_factor(training), 3)

    def test_conditional_median(self):
        training = pd.DataFrame({"pre": [2] * 5 + [4, 4], "C": [0, 1, 2, 2, 3, 0, 0]})
        test = pd.DataFrame({"pre": [4, 2, 6]}, index=[10, 4, 12])
        values = group_median(training, test, "C", ["pre"])
        np.testing.assert_array_equal(values, [1, 2, 1])

    def test_gain_cannot_exceed_test_maximum(self):
        values = predict("median", pd.DataFrame({"S": [2, 3, 2]}), pd.DataFrame({"pre": [6, 5, 4]}), "S")
        np.testing.assert_array_equal(values, [0, 1, 2])

    def test_cluster_interval(self):
        self.assertEqual(cluster_interval(["a", "a", "b"], [2, 2, 2]), (2, 2, 2))

    def test_projection_is_checked_against_local_source(self):
        raw = pd.DataFrame({
            "tutor_group": ["G02"], "experiment_group": ["IRIS"],
            "pre-know-total": [1], "post-know-total": [2],
            "post-coding-gap-total": [3], "exercise_score_artemis": [88.9],
        })
        subset = pd.DataFrame({
            "source_line": [1], "tutor_group": ["02"], "condition": ["I"],
            "pre": [1], "post": [2], "comprehension": [3], "exercise_score": [88.9],
        })
        check_projection(raw, subset)
        with self.assertRaises(AssertionError):
            check_projection(raw, subset.assign(post=1))


class TestJointSessions(unittest.TestCase):
    """Искусственные сессии проверяют только работу кода B3."""

    def setUp(self):
        row = dict.fromkeys(SESSION_COLUMNS, np.nan)
        row.update(
            session_id="example", developer_id="d", task_id="t", status="complete",
            duration_min=10, deadline_min=15, n_tests=5, n_passed=4,
            maintainability_score=3, critical_defect=0, baseline_skill=4, transfer_score=6,
            transfer_day=7, C_explain=2, C_predict=2, C_locate=1, C_modify=1, C_debug=2,
        )
        self.sessions = pd.DataFrame([row])
        self.events = pd.DataFrame([
            ["example", 0, 2, "understand", 1],
            ["example", 2, 4, "specify", 1],
            ["example", 4, 7, "generate_wait", 0],
            ["example", 7, 9, "review", 1],
            ["example", 9, 10, "integrate", 1],
        ], columns=EVENT_COLUMNS)

    def test_template_columns(self):
        for name, columns in [("sessions", SESSION_COLUMNS), ("events", EVENT_COLUMNS)]:
            path = ROOT / f"data/rq3/joint_{name}_template.csv"
            self.assertEqual(pd.read_csv(path).columns.tolist(), columns)

    def test_complete(self):
        row = score_sessions(self.sessions, self.events).iloc[0]
        self.assertEqual((row.T_total, row.T_h, row.V), (10, 7, 2))
        self.assertEqual((row.Q_func, row.Q_maint, row.Q_critical, row.C, row.S), (0.8, 3, 0, 8, 2))

    def test_gap_or_overlap(self):
        for start in (1, 3):
            events = self.events.copy()
            events.loc[1, "start_min"] = start
            row = score_sessions(self.sessions, events).iloc[0]
            self.assertFalse(row.trace_valid)
            self.assertTrue(pd.isna(row.T_h) and pd.isna(row.V))
            self.assertEqual(row.T_total, 10)

    def test_missing_scores(self):
        sessions = self.sessions.assign(C_debug=np.nan, transfer_day=2)
        row = score_sessions(sessions, self.events).iloc[0]
        self.assertTrue(pd.isna(row.C) and pd.isna(row.S))

    def test_invalid_ids_and_timeout(self):
        with self.assertRaises(ValueError):
            score_sessions(self.sessions, self.events.assign(session_id="unknown"))
        with self.assertRaises(ValueError):
            score_sessions(self.sessions.assign(status="timeout"), self.events)

    def test_insufficient_observations(self):
        with self.assertRaises(ValueError):
            validate_full(score_sessions(self.sessions, self.events))

    def test_all_outputs_on_synthetic_traces(self):
        sessions = pd.concat([
            self.sessions.assign(session_id=str(i), developer_id=str(i)) for i in range(10)
        ])
        events = pd.concat([self.events.assign(session_id=str(i)) for i in range(10)])
        scored = score_sessions(sessions, events)
        metrics, predictions = validate_full(scored)
        self.assertEqual(len(metrics), 19)
        self.assertTrue(metrics.n.eq(10).all())
        self.assertTrue(predictions.structured_T_h.eq(7).all())
        self.assertTrue(predictions.structured_V.eq(2).all())
        self.assertTrue(predictions.structured_T_total.eq(10).all())


if __name__ == "__main__":
    unittest.main()
