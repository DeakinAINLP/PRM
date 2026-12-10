"""Small CPU checks of the optional PyTorch operators."""
import importlib.util
import unittest
from pathlib import Path

from prm_complementarity.data import read_questions

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "optional PyTorch dependency")
class FusionTests(unittest.TestCase):
    def test_softmin_and_six_operators(self):
        import torch
        from prm_complementarity.learn import Fuser, moments, tensorize
        questions = read_questions(ROOT / "examples/features_train.jsonl")
        for level in ("step", "trajectory"):
            for operator in ("fixed", "gating", "residual"):
                config = {"heads": ["A", "B"], "level": level, "operator": operator,
                          "features": "hidden", "aggregators": ["skip_last_mean", "min"]}
                bags, widths = tensorize(questions, config)
                mean, sd = moments(bags, level)
                model = Fuser(config, widths).eval()
                scores = model(bags[0], (mean, sd))
                for i, (steps, trajectory, _) in enumerate(bags[0]["candidates"]):
                    if level == "step":
                        equal = ((steps - mean) / sd).mean(1)
                        expected = torch.sum(torch.softmax(-equal / 0.3, dim=0) * equal)
                    else:
                        expected = ((trajectory - mean) / sd).mean()
                    self.assertAlmostEqual(float(scores[i].detach()), float(expected), places=5)

    def test_prefix_feature_padding(self):
        import torch
        from prm_complementarity.learn import last_token_features
        vectors = torch.tensor([[[1.], [2.], [0.]], [[0.], [3.], [4.]]])
        mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
        self.assertEqual(last_token_features(vectors, mask).tolist(), [[2.], [4.]])

    def test_score_training(self):
        import torch
        from prm_complementarity.learn import tensorize, train
        questions = read_questions(ROOT / "examples/features_train.jsonl")
        for q in questions:
            for candidate in q["candidates"]:
                for step in candidate["steps"]:
                    step.pop("hidden")
        config = {"heads": ["A", "B"], "level": "step", "operator": "residual",
                  "features": "scores", "aggregators": ["skip_last_mean", "min"]}
        bags, widths = tensorize(questions, config)
        model, stats, _, _ = train(config, widths, bags, epochs=1, seed=1, batch_size=2)
        self.assertTrue(torch.isfinite(model(bags[0], stats)).all())


if __name__ == "__main__":
    unittest.main()
