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
            with self.assertRaisesRegex(AssertionError, "requested aggregation needs step scores"):
                run_script("compare_channels.py", "--caches", p / "A.pt", "--candidate-cap", "3",
                           "--agg", "A:min", "--out", p / "summary.md")

    def import_reference(self, module):
        from unittest.mock import patch
        import importlib
        with patch.object(sys, "path", [str(MEDICAL)] + sys.path):
            return importlib.import_module(module)

    def test_native_aggregators(self):
        scorer = self.import_reference("score_scalar")
        self.assertEqual(scorer.resolve_default_agg("reachability", None, "Likelihood"), "product")
        self.assertEqual(scorer.resolve_default_agg("correctness", None, "medprm"), "min")
        self.assertEqual(scorer.resolve_default_agg("correctness", None, "Correctness"), "skip_last_mean")
        self.assertEqual(scorer.resolve_default_agg("correctness", "last", "MedPRM"), "last")

    def test_medqa_generation_uses_option_text_and_gold_letter(self):
        generator = self.import_reference("generate")
        raw = {"question_id": 16, "question": "Choose.", "options": {"B": "second", "A": "first"},
               "answer": "second", "answer_idx": "B"}
        row = generator.normalize_question(raw)
        upstream = {k: v for k, v in raw.items() if k != "question_id"}
        self.assertEqual(generator.normalize_question(upstream, 16), row)
        self.assertEqual(generator.build_full_question(row), "Choose.\n\nOptions:\n  A. first\n  B. second")
        reported, = generator.process_outputs_into_records([row], [["The answer is B."]], 1.0)
        self.assertTrue(reported["vote"]["is_correct"])
        self.assertTrue(reported["trajectories"][0]["is_correct"])
        self.assertRaises(ValueError, generator.normalize_question, dict(raw, answer_idx="second"))
        self.assertRaises(ValueError, generator.normalize_question, dict(raw, question_id=None))

    def test_original_training_bags_preserve_folds_and_repeated_candidates(self):
        import gzip
        archive = MEDICAL.parents[1] / "experiments/medqa/data/copr_train_step_scores.jsonl.gz"
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "bags.jsonl"
            run_script("build_fusion_bags.py", "--from-step-scores", archive, "--out", dest)
            with gzip.open(archive, "rt") as source:
                raw = [json.loads(line) for line in source]
            bags = [json.loads(line) for line in dest.read_text().splitlines()]
            self.assertEqual(len(bags), 1117)
            self.assertEqual(len(bags), len(raw))
            for row, bag in zip(raw, bags):
                self.assertEqual((row["question_id"], row["fold"]), (bag["qid"], bag["fold"]))
                self.assertEqual(list(zip(row["candidate_ids"], row["correct"])),
                                 [(t["traj_idx"], t["label"]) for t in bag["trajs"]])

    def test_scoring_resume_keeps_complete_questions(self):
        io = self.import_reference("record_io")
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "partial.jsonl"
            first = json.dumps({"qid": 1, "records": [{"qid": 1}]})
            p.write_text(first + "\n" + '{"qid":2,')
            self.assertEqual(io.load_done_qids(p), {1})
            self.assertEqual(p.read_text(), first + "\n")
            p.write_text(first)
            self.assertEqual(io.load_done_qids(p), {1})
            self.assertTrue(p.read_text().endswith("\n"))
            self.assertRaises(ValueError, io.read_partial_records, p, {1, 2})
            self.assertEqual(io.read_partial_records(p, {1}), [{"qid": 1}])
            p.write_text(first + "\nnot JSON\n")
            self.assertRaises(ValueError, io.load_done_qids, p)

    def test_label_resume_is_step_or_tree_complete(self):
        io = self.import_reference("record_io")
        tree = self.import_reference("label_tree")
        rollout = self.import_reference("label_rollout")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "labels.jsonl"
            record = {"qid": 3, "traj_idx": 0, "depth": 1}
            path.write_text(json.dumps(record) + '\n{"qid":')
            self.assertEqual(io.labeled_steps(path), {(3, 0, 1)})
            rows = rollout.label_rows_for_traj(3, 0, "Question", ["one", "two", "three"], {1: 0.5}, 1, [1, 2])
            self.assertEqual([(r["depth"], r["target"]) for r in rows], [(2, 0.5), (3, 1.0)])
            complete = json.dumps(dict(record, tree_nodes=1)) + "\n"
            partial = json.dumps(dict(record, qid=4, tree_nodes=2)) + "\n"
            path.write_text(complete + partial)
            self.assertEqual(tree.load_done(path), ({3}, 1))
            self.assertEqual(path.read_text(), complete)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                         "optional PyTorch and NumPy dependencies")
    def test_incomplete_and_misaligned_feature_shards(self):
        import torch
        extractor = self.import_reference("extract_features")
        trainer = self.import_reference("fit_fusion")
        features = {"label": 1, "step_scores": [.4, .5], "hiddens": torch.zeros(2, 3)}
        shard = {7: {"trajs": {0: features}}}
        self.assertRaises(ValueError, extractor.check_shard, shard, [7, 8], {7: {0}, 8: {0}}, 1)
        self.assertRaises(ValueError, extractor.check_shard, shard, [7], {7: None}, 32)
        extractor.check_shard(shard, [7], {7: {0}}, 1)
        short = dict(features, step_scores=[.4], hiddens=torch.zeros(1, 3))
        self.assertRaises(ValueError, trainer.check_feature_pair, 7, 0, features, short, 1)
        with tempfile.TemporaryDirectory() as temp:
            bag = Path(temp) / "bag.jsonl"
            bag.write_text(json.dumps({"qid": 7, "fold": 0, "trajs": [{"traj_idx": 1, "label": 1}]}) + "\n")
            self.assertRaises(ValueError, trainer.build_dataset, bag, shard, shard, "min", "min")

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
