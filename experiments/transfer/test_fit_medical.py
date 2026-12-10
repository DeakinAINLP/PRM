"""Check target refitting and scoring together on a small five-fold feature pool."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from fit_medical import fit_target, training_bags, training_split
from score_medical import load_conditions, score_question

from fit_fusion import Cell, std_stats


class TestTargetFit(unittest.TestCase):
    def test_fold_refit_and_score(self):
        torch.manual_seed(15)
        folds, aliases = training_split("mmlu")
        self.assertEqual(len(folds), 132)
        self.assertEqual(len(training_split("pubmedqa")[0]), 500)
        # Take two official question IDs per fold. Use synthetic hidden vectors and
        # outcomes, including one all-wrong question that still contributes to scaling.
        sample = {q: fold for fold in range(5)
                  for q in [q for q in folds if folds[q] == fold][:2]}
        keys = [int(k) for k, q in aliases.items() if k.isdecimal() and q in sample]
        co, pr = {}, {}
        for qid in reversed(keys):
            co[qid], pr[qid] = {"trajs": {}}, {"trajs": {}}
            for i in range(32):
                for head in (co, pr):
                    head[qid]["trajs"][i] = {"label": int(i < 12 and qid != keys[0]),
                                              "step_scores": torch.rand(1 + i % 2).tolist(),
                                              "hiddens": torch.randn(1 + i % 2, 2)}
        source_stats = {"la": [0.1, 1.5], "lb": [0.5, 0.8], "zA": [0, 1], "zB": [0, 1]}
        with TemporaryDirectory() as directory:
            path = Path(directory)
            a, b = path / "co.pt", path / "pr.pt"
            torch.save(co, a)
            torch.save(pr, b)
            bags = training_bags([a], [b], sample, aliases, 2)
            self.assertEqual([q["qid"] for q in bags], list(sample))
            model = Cell("step_free", 2)
            src = path / "source.pt"
            torch.save({"kind": "step_free", "agg_a": "skip_last_mean", "agg_b": "min", "tau": 0.3,
                        "seed": 0, "stats": source_stats, "state": model.state_dict()}, src)
            dest = path / "refits"
            fit_target(bags, source_stats, 2, 0, dest)
            for cell in ("ST", "TT"):
                meta = json.loads((dest / cell / "METADATA.json").read_text())
                best = meta["fold_best_epoch_indices"]
                self.assertEqual(len(best), 5)
                self.assertEqual(meta["fixed_refit_epochs"], sorted(best)[2] + 1)
            self.assertEqual(json.loads((dest / "ST/STATS.json").read_text()), source_stats)
            expected = {key: list(pair) for key, pair in std_stats(bags).items()}
            self.assertEqual(json.loads((dest / "TT/STATS.json").read_text()), expected)
            conditions, width = load_conditions(src, dest / "ST", dest / "TT")
            result = score_question(co[keys[1]]["trajs"], pr[keys[1]]["trajs"], conditions, width)
            self.assertEqual(set(result["conditions"]), {"source_fuser", "target_fuser",
                                                         "target_scale", "target_weights"})
            self.assertNotEqual(result["conditions"]["target_weights"]["scores"],
                                result["conditions"]["target_fuser"]["scores"])
            with self.assertRaises(ValueError):
                training_bags([a], [b], dict(list(sample.items())[:-1]), aliases, 2)


if __name__ == "__main__":
    unittest.main()
