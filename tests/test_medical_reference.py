"""Small CPU checks for the reference medical preparation and fusion scripts."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

MEDICAL = Path(__file__).resolve().parents[1] / "research" / "medical"


def run_script(name, *arguments):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", FUSION_THREADS="1", OMP_NUM_THREADS="1")
    process = subprocess.run([sys.executable, "-B", str(MEDICAL / name), *map(str, arguments)],
                             text=True, capture_output=True, env=env)
    if process.returncode:
        raise AssertionError(process.stderr + process.stdout)
    return process


class MedicalReferenceTests(unittest.TestCase):
    def test_outcome_protocols(self):
        spec = importlib.util.spec_from_file_location("medical_answers", MEDICAL / "answers.py")
        answers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(answers)
        self.assertTrue(answers.strict_option_match("b", "B"))
        for pred, gold in [(None, None), ("", ""), ("long answer", "long answer"), ("second", "B")]:
            self.assertFalse(answers.strict_option_match(pred, gold))
        self.assertTrue(answers.exact_match("second", "B", options=["first", "second"]))
        self.assertFalse(answers.exact_match("", "B", options=["first", "second"]))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                         "optional PyTorch and NumPy dependencies")
    def test_correlation_is_questionwise_with_midranks_and_slot_cap(self):
        import torch
        # The first question has a tie, the second has constant scores, and
        # large offsets across questions make a pooled correlation misleading.
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            items = {"A": [[1, 1, 3, 99], [50, 50, 50, 99]],
                     "B": [[3, 2, 1, 99], [50, 51, 52, 99]]}
            for method, matrix in items.items():
                records = [{"qid": q, "traj_idx": t, "is_correct": int(t == 0), "score": value}
                           for q, row in enumerate(matrix) for t, value in enumerate(row)]
                torch.save({"method": method, "records": records}, p / (method + ".pt"))
            run_script("compare_channels.py", "--caches", p / "A.pt", p / "B.pt",
                       "--candidate-cap", "3", "--out", p / "summary.md")
            content = (p / "summary.md").read_text()
            self.assertIn("joined trajectories = 6 over 2 questions", content)
            self.assertIn("| **A** | 1.00 | -0.87 |", content)

    def test_public_label_preparation(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            record = {"question_id": 42, "question": "Choose a letter.", "options": ["one", "two"],
                      "related_docs": ["Example evidence."],
                      "solutions": [{"prm_processed_solution": "Step 1: First.киStep 2: Second.",
                                     "prm_gemini_label": [1, 0], "orm_label": 0}]}
            (p / "source.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            run_script("prepare_medprm.py", "--in", p / "source.jsonl", "--out", p / "rows.jsonl",
                       "--target_steps", "2")
            rows = [json.loads(s) for s in (p / "rows.jsonl").read_text().splitlines()]
            self.assertEqual(sorted(r["y_rag"] for r in rows), [0, 1])
            self.assertEqual({r["qid"] for r in rows}, {42})
            self.assertTrue(all("Example evidence." in r["input_with_evi"] for r in rows))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                         "optional PyTorch and NumPy dependencies")
    def test_full_reference_fit_and_replay(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            for split, ids in (("train", range(5)), ("test", range(10, 12))):
                for head, offset in (("a", 0), ("b", 0.05)):
                    samples = {}
                    for q in ids:
                        samples[q] = {"trajs": {i: {
                            "label": int(i == q % 2),
                            "step_scores": [0.3 + offset + 0.1 * i, 0.5 - offset + 0.05 * i],
                            "hiddens": torch.tensor([[float(i), 0.5], [0.8, float(q)]]),
                        } for i in range(2)}}
                    folder = p / f"{split}-{head}"
                    folder.mkdir()
                    torch.save(samples, folder / "shard_0000.pt")
            with (p / "bags.jsonl").open("w", encoding="utf-8") as out:
                for q in range(5):
                    bag = {"qid": q, "fold": q, "trajs": [{"traj_idx": i, "label": int(i == q % 2)} for i in range(2)]}
                    print(json.dumps(bag), file=out)
            args = ["--out_dir", p / "model", "--eval_test", p / "test-a", p / "test-b"]
            run_script("fit_fusion.py", "--bags", p / "bags.jsonl", "--hidden_a", p / "train-a",
                       "--hidden_b", p / "train-b", "--epochs", "1", *args)
            pick_file = p / "model" / "test_picks.json"
            picks = json.loads(pick_file.read_bytes())
            self.assertEqual(len(picks), 11)
            self.assertTrue(all(set(by_question) == {"10", "11"} for by_question in picks.values()))
            run_script("fit_fusion.py", "--eval_only", "--cells", "step_free", *args, "--report_name", "replay.md")
            replay = json.loads((p / "model" / "replay_picks.json").read_bytes())
            self.assertEqual(replay, {k: picks[k] for k in ("step_free", "headA", "headB")})


if __name__ == "__main__":
    unittest.main()
