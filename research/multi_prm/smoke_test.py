"""Exercise the matched network and file interface using synthetic CPU features."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from engine import Config, Fusion, HEADS, make_packs, standardization
from run import main, read_features


def write_manifest(directory, tag, count):
    manifest = directory / f"{tag}.jsonl"
    generator = torch.Generator().manual_seed(7)
    with manifest.open("w", encoding="utf-8") as f:
        for q in range(count):
            qid = f"{tag}-{q}"
            path = directory / f"{qid}.pt"
            probabilities, hidden = {}, {}
            for head in HEADS:
                probabilities[head] = [torch.rand(1 + (i % 2), generator=generator) for i in range(32)]
                hidden[head] = [torch.randn(1 + (i % 2), 2, generator=generator) for i in range(32)]
            torch.save({"question_id": qid, "candidate_ids": list(range(32)),
                        "correct": [int(i % 3 == 0) for i in range(32)],
                        "probabilities": probabilities, "hidden": hidden}, path)
            f.write(json.dumps({"question_id": qid, "group_id": qid, "fold": q % 5,
                                "features": path.name}) + "\n")
    return manifest


class MatchedExperiment(unittest.TestCase):
    def test_budget_and_missing_features(self):
        self.assertEqual(sum(p.numel() for p in Fusion(Config(HEADS)).parameters()), 1204417)
        self.assertEqual(sum(p.numel() for p in Fusion(Config(("medprm",))).parameters()), 1204417)
        with tempfile.TemporaryDirectory() as temp:
            train = write_manifest(Path(temp), "train", 1)
            active = ("correctness", "medprm")
            bags = read_features(train, active, training=True)
            self.assertEqual(set(bags[0]["hidden"]), set(active))
            config = Config(active, 2)
            pack = make_packs(bags, config, standardization(bags, config))[0]
            co, missing, mp = pack["Xs"].split(2, dim=-1)
            torch.testing.assert_close(missing, (co + mp) / 2)

    def test_evaluation_output_cannot_overwrite_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "fuser.pt"
            checkpoint.write_bytes(b"existing checkpoint")
            args = ["run.py", "predict", "--input", "test.jsonl",
                    "--model", str(checkpoint), "--output", str(checkpoint)]
            with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(checkpoint.read_bytes(), b"existing checkpoint")

    def test_fit_predict_and_fold(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            train = write_manifest(out, "train", 5)
            evaluation = write_manifest(out, "test", 2)
            model, oof, picks = out / "tiny.pt", out / "oof.jsonl", out / "predictions.jsonl"
            args = ["run.py", "fit", "--train", str(train), "--heads", *HEADS, "--model",
                    str(model), "--epochs", "1", "--hold-out-fold", "1", "--oof-predictions", str(oof)]
            with patch.object(sys, "argv", args):
                main()
            self.assertEqual(json.loads(oof.read_text())["question_id"], "train-1")
            with patch.object(sys, "argv", ["run.py", "predict", "--input", str(evaluation),
                                            "--model", str(model), "--output", str(picks)]):
                main()
            self.assertEqual(len(read_features(evaluation, HEADS, training=False)), 2)
            rows = [json.loads(line) for line in picks.read_text().splitlines()]
            self.assertEqual([r["question_id"] for r in rows], ["test-0", "test-1"])
            for row in rows:
                scores = row["scores_in_candidate_order"]
                self.assertEqual(len(scores), 32)
                self.assertEqual(row["candidate_id"], max(range(32), key=scores.__getitem__))


if __name__ == "__main__":
    unittest.main()
