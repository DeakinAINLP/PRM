"""Cross-check the joins and units used by the published numerical records."""
import csv
import gzip
from itertools import zip_longest
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1] / "experiments"
DATA = ROOT / "medqa" / "data"


class ReleasedRecordsTests(unittest.TestCase):
    def test_step_scores_share_question_candidate_and_step_order(self):
        test_labels = {}
        for split, questions, slots in (("train", 1117, 12), ("test", 1273, 32)):
            seen = set()
            with gzip.open(DATA / f"copr_{split}_step_scores.jsonl.gz", "rt") as a, \
                 gzip.open(DATA / f"medprm_rollout_{split}.jsonl.gz", "rt") as b:
                for a_line, b_line in zip_longest(a, b):
                    self.assertTrue(a_line and b_line, "Unpaired step-score row")
                    left, right = json.loads(a_line), json.loads(b_line)
                    qid = left["question_id"]
                    self.assertNotIn(qid, seen)
                    seen.add(qid)
                    for k in ("question_id", "candidate_ids", "correct"):
                        self.assertEqual(left[k], right[k])
                    if split == "train":
                        self.assertEqual(left["fold"], right["fold"])
                        self.assertIn(left["fold"], range(5))
                    else:
                        self.assertEqual(left["candidate_ids"], list(range(slots)))
                        test_labels[qid] = left["correct"]
                    self.assertEqual(len(left["candidate_ids"]), slots)
                    self.assertEqual(len(left["correct"]), slots)
                    self.assertTrue(all(value in (0, 1) for value in left["correct"]))
                    expected = [len(steps) for steps in left["correctness_steps"]]
                    self.assertEqual(len(expected), slots)
                    self.assertTrue(all(expected))
                    for head in (left["correctness_steps"], left["progress_steps"],
                                 right["medprm_steps"], right["rollout_steps"]):
                        self.assertEqual([len(steps) for steps in head], expected)
                        self.assertTrue(all(0 <= p <= 1 for steps in head for p in steps))
            self.assertEqual(len(seen), questions)
        self.assertEqual(sum(any(labels) for labels in test_labels.values()), 1204)

        with gzip.open(DATA / "original_test.csv.gz", "rt") as source:
            for row in csv.DictReader(source):
                labels = test_labels[int(row["question_id"])]
                for head in ("head1", "head2"):
                    index = int(row[head + "_candidate"])
                    self.assertIn(index, range(len(labels)))
                    self.assertEqual(int(row[head + "_hit"]), labels[index])

    def test_nine_prm_pair_summary_agrees_with_native_accuracy(self):
        with (DATA / "single_prm_metrics.csv").open(newline="") as source:
            accuracies = {r["prm"]: float(r["selection_accuracy"]) for r in csv.DictReader(source)}
        self.assertEqual(len(accuracies), 9)
        pairs = set()
        with (ROOT / "design_controls" / "data" / "nine_prm_pairs.csv").open(newline="") as source:
            for row in csv.DictReader(source):
                a, b = row["prm1"], row["prm2"]
                pair = frozenset((a, b))
                self.assertEqual(len(pair), 2)
                self.assertNotIn(pair, pairs)
                pairs.add(pair)
                oracle = float(row["pair_oracle"])
                self.assertAlmostEqual(oracle, 1 - float(row["both_wrong"]))
                self.assertAlmostEqual(float(row["headroom"]), oracle - max(accuracies[a], accuracies[b]))
        self.assertEqual(len(pairs), 36)


if __name__ == "__main__":
    unittest.main()
