"""Проверки выборок, кодировок и согласованности с выгрузками автора."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from human_ai.rq1.data import EARLY, LATE, harmonize
from human_ai.rq1.pipeline import INPUT, ROOT, analyze, save_results
from human_ai.rq1.summaries import review_distribution


class TestRerun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = analyze()
        cls.tasks = cls.results["metr_tasks_harmonized"]

    def test_sample_sizes(self):
        tasks = self.tasks
        self.assertEqual(tasks.groupby("wave").size().to_dict(), {EARLY: 246, LATE: 828})
        self.assertEqual(tasks.total_time.gt(0).sum(), 1073)
        self.assertEqual(tasks.review_observed.sum(), 1058)
        self.assertEqual(tasks.developer_key.nunique(), 69)
        self.assertEqual(tasks.posthoc_perceived_ai_speedup_pct.count(), 823)
        self.assertEqual(tasks.loc[tasks.wave == EARLY, "prior_experience"].count(), 159)

    def test_missing_review_is_not_a_measured_zero(self):
        missing = self.tasks.loc[~self.tasks.review_observed]
        self.assertEqual(len(missing), 16)
        self.assertTrue(missing.review_positive.isna().all())
        self.assertTrue(missing.total_time.eq(missing.initial_time).all())
        examples = pd.DataFrame({
            "wave": [EARLY] * 3, "treatment": ["AI-allowed"] * 3,
            "post_review_time": [0, np.nan, 14],
        })
        row = review_distribution(examples).iloc[0]
        self.assertEqual(row.n_review_observed, 2)
        self.assertEqual(row.share_with_positive_review, 0.5)
        self.assertEqual(row.median_review_if_positive_min, 14)

    def test_against_archived_calculations(self):
        directory = ROOT / "reference" / "rq1"
        paths = [directory / "tables", directory / "derived" / "output"]
        with TemporaryDirectory() as temp:
            save_results(self.results, Path(temp), plots=False)
            for name in [
                "A1_time_summary", "A1_experience_summary", "A1_AI_time_effect",
                "A1_perceived_vs_measured", "A1_verification_review_burden", "A2_perceived_effort",
                "metr_tasks_harmonized", "post_review_conditional_summary",
                "case_calibration_by_wave_treatment", "metr_wave_interaction_model_cluster_robust",
                "wave_ai_effects_cluster_robust", "rq2_ai_x_experience",
                "rq2_predictive_baseline_corrected", "cups_feature_audit",
            ]:
                with self.subTest(table=name):
                    source = next(p / f"{name}.csv" for p in paths if (p / f"{name}.csv").exists())
                    expected = pd.read_csv(source)
                    actual = pd.read_csv(Path(temp) / "tables" / f"{name}.csv")
                    if name == "metr_tasks_harmonized":
                        for frame in (actual, expected):
                            frame.sort_values(["wave", "task_id"], inplace=True, ignore_index=True)
                    if name == "wave_ai_effects_cluster_robust":
                        # В архиве сохранён только p для Early. Теперь есть и контраст Late.
                        self.assertAlmostEqual(actual.loc[1, "p_value"], 0.401767, places=5)
                        expected.loc[1, "p_value"] = actual.loc[1, "p_value"]
                    pd.testing.assert_frame_equal(
                        actual, expected, check_dtype=False, check_exact=False, rtol=1e-7, atol=1e-10,
                    )

    def test_groups_are_reproducible_up_to_label_permutation(self):
        original = pd.read_csv(ROOT / "reference/rq1/derived/output/cups_interaction_profiles_v31.csv")
        labels = self.results["cups_interaction_profiles_v31"].exploratory_cluster_v31
        old_labels = original.exploratory_cluster_v31
        np.testing.assert_array_equal(
            np.equal.outer(labels.to_numpy(), labels.to_numpy()),
            np.equal.outer(old_labels.to_numpy(), old_labels.to_numpy()),
        )


class TestInput(unittest.TestCase):
    def test_conflicting_assignment(self):
        early = pd.read_csv(INPUT / "metr_early_clean.csv")
        early.loc[0, "ai_treatment"] = 1 - early.loc[0, "ai_treatment"]
        with self.assertRaisesRegex(ValueError, "кодировке"):
            harmonize(early, pd.read_csv(INPUT / "metr_late_complete_clean.csv"))

    def test_raw_column_names(self):
        early = pd.read_csv(INPUT / "metr_early_clean.csv")
        late = pd.read_csv(INPUT / "metr_late_complete_clean.csv")
        raw_early = early.drop(columns="treatment").rename(columns={
            "developer_id": "dev_id", "task_id": "issue_id",
            "estimated_time_ai": "predicted_time_ai_allowed",
            "estimated_time_no_ai": "predicted_time_no_ai",
            "initial_time": "initial_implementation_time",
            "post_review_time": "post_review_implementation_time",
        })
        raw_late = late.drop(columns="ai_treatment").rename(columns={
            "developer_id": "developerId", "task_id": "id", "treatment": "treatmentAssignment",
            "prior_experience": "priorExperience", "estimated_time_ai": "estimatedTimeWithAI",
            "estimated_time_no_ai": "estimatedTimeWithoutAI", "initial_time": "initialImplementationTime",
            "post_review_time": "postReviewImplementationTime", "is_panel_developer": "isPanelDeveloper",
            "perceived_effort": "perceivedEffort", "estimated_time_other_treatment": "estimatedTimeOtherTreatment",
        })
        pd.testing.assert_frame_equal(harmonize(early, late), harmonize(raw_early, raw_late))


if __name__ == "__main__":
    unittest.main()
