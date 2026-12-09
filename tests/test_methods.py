"""Checks for tie handling, outcome groups and training-only calibration."""
import unittest
from pathlib import Path

from prm_complementarity.data import read_questions
from prm_complementarity.metrics import compare, conditional_auc, fit_scale, midranks, spearman

ROOT = Path(__file__).resolve().parents[1]


class ComparisonTests(unittest.TestCase):
    def test_ranks_and_auc(self):
        self.assertEqual(midranks([2, 1, 2]), [2.5, 1, 2.5])
        self.assertAlmostEqual(spearman([5, 2, 3], [5, 8, 6]), -1.0)
        self.assertIsNone(spearman([2, 2], [4, 2]))
        self.assertEqual(conditional_auc([1, 1], [1, 0]), 0.5)
        self.assertIsNone(conditional_auc([2, 1], [1, 1]))

    def test_gain_decomposition(self):
        questions = read_questions(ROOT / "examples/scores.jsonl")
        metrics, picks = compare(questions, ["A", "B"])
        self.assertEqual(metrics["questions_by_group"], {"only_one_correct": 1, "both_wrong": 1, "both_correct": 1})
        self.assertEqual(picks[0]["fusion_pick"], "w")
        self.assertEqual(metrics["fusion_accuracy"], 1.0)
        self.assertAlmostEqual(sum(metrics["change_by_group_pp"].values()), metrics["gain_over_stronger_pp"])
        self.assertAlmostEqual(metrics["change_by_group_pp"]["both_wrong"], 100 / 3)

    def test_calibration(self):
        questions = read_questions(ROOT / "examples/scores.jsonl")
        train = read_questions(ROOT / "examples/calibration.jsonl", require_labels=False)
        stats = fit_scale(train, ["A", "B"])
        self.assertAlmostEqual(stats["A"][0], 2)
        metrics, _ = compare(questions, ["A", "B"], stats)
        self.assertEqual(metrics["fusion"], "standardized_score_average")
        self.assertAlmostEqual(metrics["fusion_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
