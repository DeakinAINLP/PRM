"""Checks for candidate identity, ties and the per-question native score metrics."""
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from native_scores import load_pool, summarize


class TestNativeScores(unittest.TestCase):
    def test_questionwise_ranking_and_picks(self):
        scores = np.array([[[2, 2, 1], [1, 1, 1], [3, 2, 1]],
                           [[1, 2, 3], [2, 3, 1], [3, 2, 1]]], dtype=float)
        labels = np.array([[0, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=bool)
        singles, (pair,) = summarize(scores, labels, ("A", "B"))
        self.assertAlmostEqual(singles["A"]["conditional_auc"], 0.375)
        self.assertAlmostEqual(singles["B"]["conditional_auc"], 0.75)
        self.assertAlmostEqual(singles["A"]["selection_accuracy"], 1 / 3)
        self.assertAlmostEqual(singles["B"]["selection_accuracy"], 1 / 3)
        self.assertAlmostEqual(pair["mean_spearman"], (1 - np.sqrt(3) / 2) / 2)
        self.assertAlmostEqual(pair["pair_oracle"], 2 / 3)
        self.assertAlmostEqual(pair["headroom"], 1 / 3)
        self.assertAlmostEqual(pair["both_wrong"], 1 / 3)

    def test_complete_ordered_pool(self):
        header = ["question_id", "candidate_id", "correct", "B", "A"]
        good = [[0, 1, 1, -3, 0.2], [0, 0, 0, 7, 0.5]]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv.gz"

            def read(rows, columns=header):
                with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
                    csv.writer(stream).writerows([columns, *rows])
                return load_pool(path, ("A", "B"), questions=1, candidates=2)

            scores, labels = read(good)
            np.testing.assert_array_equal(scores[:, 0, :], [[0.5, 0.2], [7, -3]])
            np.testing.assert_array_equal(labels, [[0, 1]])
            for invalid in (good[:1], good + [good[0]], [[0, -1, 1, -3, 0.2]],
                            [[0, 0, 2, -3, 0.2]], [good[0], [0, 0, 0, "nan", 0.2]]):
                with self.subTest(rows=invalid), self.assertRaises(ValueError):
                    read(invalid)
            with self.assertRaises(ValueError):
                read(good, [*header[:-1], "B"])


if __name__ == "__main__":
    unittest.main()
