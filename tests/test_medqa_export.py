"""The released PRM score files must describe the same questions and candidate slots."""
from contextlib import closing
import gzip
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples import export_medqa


class ExportTests(unittest.TestCase):
    def test_all_pairs_share_question_and_slot_ids(self):
        for left, right in combinations(export_medqa.HEADS, 2):
            pair = (left, right)
            with self.subTest(heads=pair):
                with closing(export_medqa.aligned_rows("test", pair)) as source:
                    row = next(source)
                converted = export_medqa.convert(row, "test", pair)
                candidates = converted["candidates"]
                self.assertEqual([c["trajectory_id"] for c in candidates], row["candidate_ids"])
                self.assertEqual([c["correct"] for c in candidates], row["correct"])
                self.assertEqual(set(candidates[0]["scores"]), set(pair))

    def test_cross_file_fold_mismatch(self):
        row = {"question_id": 7, "correct": [0, 1], "candidate_ids": [0, 1], "fold": 2}
        with TemporaryDirectory() as tmp, patch.object(export_medqa, "DATA", Path(tmp)):
            for name, fold in [("copr_train_step_scores", 2), ("medprm_rollout_train", 4)]:
                with gzip.open(Path(tmp) / (name + ".jsonl.gz"), "wt") as out:
                    out.write(json.dumps({**row, "fold": fold}) + "\n")
            with self.assertRaisesRegex(ValueError, "slot identity"):
                list(export_medqa.aligned_rows("train", ("Progress", "MedPRM")))

    def test_step_mismatch_cannot_shorten_a_candidate(self):
        row = {"question_id": 1, "candidate_ids": [0], "correct": [1],
               "progress_steps": [[0.4]], "medprm_steps": [[0.3, 0.7]]}
        with self.assertRaisesRegex(ValueError, "step probabilities"):
            export_medqa.convert(row, "test", ("MedPRM", "Progress"))


if __name__ == "__main__":
    unittest.main()
