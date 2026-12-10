"""Compare the four transfer conditions to the independent original medical fuser."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

from score_medical import load_conditions, score_question

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research" / "medical"))
from fit_fusion import Cell, make_pack, pack_scores
from losses import safe_logit


class TestMedicalTransfer(unittest.TestCase):
    def test_four_conditions(self):
        torch.manual_seed(17)
        width = 2
        models = [Cell("step_free", width).eval() for _ in range(3)]
        for model in models:
            torch.nn.init.normal_(model.mlp.net[-1].weight, std=0.2)
        source_stats = {"la": [0.1, 1.1], "lb": [0.5, 0.9], "zA": [0, 1], "zB": [0, 1]}
        target_stats = {**source_stats, "la": [-0.5, 0.4], "lb": [0.2, 1.3]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            torch.save({"kind": "step_free", "state": models[0].state_dict(), "agg_a": "skip_last_mean",
                        "agg_b": "min", "tau": 0.3, "stats": source_stats, "seed": 1}, path / "source.pt")
            for cell, model, stats in (("ST", models[1], source_stats), ("TT", models[2], target_stats)):
                (path / cell).mkdir()
                torch.save(model.state_dict(), path / cell / "MODEL.pt")
                (path / cell / "STATS.json").write_text(json.dumps(stats))
                (path / cell / "METADATA.json").write_text(json.dumps(
                    {"cell": cell, "seed": 1, "fixed_refit_epochs": 2}))
            conditions, inferred = load_conditions(path / "source.pt", path / "ST", path / "TT")
        self.assertEqual(inferred, width)
        co, pr = {}, {}
        for cid, n in [(7, 2), (1, 1), (5, 3)]:
            for head in [co, pr]:
                head[cid] = {"step_scores": torch.rand(n).tolist(), "hiddens": torch.randn(n, width)}
        result = score_question(co, pr, conditions, width)
        self.assertEqual(result["candidate_ids"], [7, 1, 5])
        # The original packer uses the labels list to mark the candidate span. Labels and
        # native trajectory scores have no role in the step-level prediction.
        original = {"labels": [0, 0, 0], "tzA": torch.zeros(3), "tzB": torch.zeros(3),
                    "hcat": [torch.cat((co[i]["hiddens"], pr[i]["hiddens"]), dim=1) for i in co]}
        for key, head in (("la", co), ("lb", pr)):
            original[key] = [torch.tensor([safe_logit(x) for x in row["step_scores"]])
                             for row in head.values()]
        references = [("source_fuser", models[0], source_stats), ("target_scale", models[0], target_stats),
                      ("target_weights", models[1], source_stats), ("target_fuser", models[2], target_stats)]
        for name, model, stats in references:
            with self.subTest(name=name), torch.no_grad():
                pack, = make_pack([original], "step_free", stats, width)
                expected, _ = pack_scores(model, pack)
                actual = result["conditions"][name]
                torch.testing.assert_close(torch.tensor(actual["scores"]), expected, atol=1e-6, rtol=1e-6)
                self.assertEqual(actual["selected_id"], result["candidate_ids"][int(expected.argmax())])
        self.assertEqual(len({tuple(row["scores"]) for row in result["conditions"].values()}), 4)


if __name__ == "__main__":
    unittest.main()
