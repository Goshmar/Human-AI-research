"""Контроль воспроизводимости B1/B2 и проверка правил разметки B3."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from human_ai.rq2.a3 import SESSION_INPUTS, predict_education, predict_sessions, validate_sessions
from human_ai.rq2.evaluation import cluster_interval, group_splits
from human_ai.rq2.learning import check_projection, group_median, predict, prepare_learning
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
            self.assertEqual(len(list((Path(temp) / "tables").glob("*.csv"))), 14)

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

    def test_fixed_time(self):
        fixed, old = self.tables["time_fixed_oof"], self.tables["time_oof"]
        keys = ["wave", "developer_key", "task_id", "fold"]
        pd.testing.assert_frame_equal(fixed[keys], old[keys])
        np.testing.assert_array_equal(fixed.fixed_T, old.Human_T)
        np.testing.assert_allclose(fixed.fixed_T, fixed.fixed_U + fixed.fixed_R)
        self.assertTrue(fixed.fixed_R.between(0, fixed.fixed_T).all())
        scores = self.tables["time_fixed_metrics"]
        np.testing.assert_allclose(scores.phase_L1, [66.87862, 107.8465], atol=0.0001)
        self.assertTrue(scores.max_abs_diff_human.eq(0).all())

    def test_education_rules_match_held_out_forecasts(self):
        raw = pd.read_csv(INPUT / "bassner_projection.csv", dtype={"tutor_group": str})
        data = prepare_learning(raw)
        predictions = self.tables["learning_oof"]
        for train, test in group_splits(data, "tutor_group"):
            new = predict_education(train, test[["pre", "condition"]])
            rules = [("Q", "condition-median"), ("C", "median"), ("S", "pre-median")]
            for target, name in rules:
                rows = predictions.query("target == @target and model == @name").set_index("source_line")
                column = "S_short" if target == "S" else target
                np.testing.assert_allclose(new[column], rows.loc[test.source_line, "prediction"])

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

    def artificial_history(self):
        sessions = pd.concat([
            self.sessions.assign(session_id=str(i), developer_id=str(i), estimated_assigned=12,
                                 ai_condition=i % 2, n_passed=3 + i % 2)
            for i in range(20)
        ])
        events = pd.concat([self.events.assign(session_id=str(i)) for i in range(20)])
        return score_sessions(sessions, events)

    def test_fixed_session_rules(self):
        data = self.artificial_history()
        metrics, predictions = validate_sessions(data)
        self.assertTrue(metrics.n.eq(len(data)).all())
        np.testing.assert_allclose(predictions.A3_T_h, 8.4)
        np.testing.assert_allclose(predictions.A3_T_inactive, 3.6)
        np.testing.assert_allclose(predictions.A3_T_total, 12)
        self.assertTrue(predictions.A3_C.eq(8).all())
        self.assertTrue(predictions.A3_V.eq(2).all())
        self.assertTrue(predictions.A3_S_transfer.isna().all())
        expected = data.set_index("session_id").loc[predictions.session_id, "Q_func"]
        np.testing.assert_allclose(predictions.A3_Q_func, expected)

    def test_active_share_baseline_uses_training_sessions_only(self):
        data = self.artificial_history()
        data["T_h"] = np.linspace(2, 9, len(data))
        metrics, forecasts = validate_sessions(data)
        active = metrics.loc[metrics.target == "T_h"]
        self.assertEqual(set(active.model), {"M0", "A3", "typical_share"})
        for _, test in forecasts.groupby("fold"):
            train = data.loc[~data.developer_id.isin(test.developer_id)]
            typical = (train.T_h / train.T_total).median()
            np.testing.assert_allclose(test.typical_share_T_h, test.human_T_total * typical)

    def test_no_active_time_without_traces_or_estimate(self):
        data = self.artificial_history()
        new = data.iloc[:1][SESSION_INPUTS]
        for pred in [predict_sessions(data.assign(trace_valid=False), new),
                     predict_sessions(data, new.assign(estimated_assigned=np.nan))]:
            self.assertTrue(pred.T_h.isna().all())
            self.assertTrue(pred.V.isna().all())
        old = score_sessions(self.sessions.drop(columns="estimated_assigned"), self.events)
        self.assertTrue(old.estimated_assigned.isna().all())

    def test_no_b3_target_leakage_and_time_bounds(self):
        data = self.artificial_history()
        data.loc[::2, "T_h"] = 6
        new = data.head(2).assign(estimated_assigned=1)
        pred = predict_sessions(data, new)
        changed = new.assign(T_total=900, T_h=900, Q_func=0, V=0, C=0)
        pd.testing.assert_frame_equal(pred, predict_sessions(data, changed))
        self.assertTrue(pred.V.between(0, pred.T_h).all())
        np.testing.assert_allclose(pred.T_h + pred.T_inactive, pred.T_total)
        with self.assertRaisesRegex(ValueError, "estimated_assigned"):
            predict_sessions(data, new.assign(estimated_assigned=-1))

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
