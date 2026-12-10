"""Regression checks for candidate grading and scorer identity on CPU."""
import io
import json
from pathlib import Path
import tempfile
import unittest

from grade import boxed_answer, grade_split
from prepare import file_id, pool_id


class MathWorkflowTests(unittest.TestCase):
    def test_final_box_and_escapes(self):
        for source, expected in [
            (r"\boxed{2} then \fbox{\frac{3}{4}}", r"\frac{3}{4}"),
            (r"\boxed{\{2\}}", r"\{2\}"),
            (r"\boxed{2} then \boxed{", None),
            (r"No box.", None),
        ]:
            self.assertEqual(boxed_answer(source), expected)

    def test_grade_order_and_missing_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            refs = [{"question_id": "b", "answer": "1"}, {"question_id": "a", "answer": "1"}]
            pools = []
            for ref in refs:
                uid = ref["question_id"]
                pool = dict(question_id=uid, problem=uid,
                            candidates=[r"\boxed{1}", r"\boxed{2}", r"\boxed{1} then \boxed{", "no box"] * 4)
                pools.append(pool)
                (root / (file_id(uid) + ".json")).write_text(json.dumps(pool))
            output = io.BytesIO()
            grade_split(root, refs, lambda a, b: a == b, output)
            rows = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([r["question_id"] for r in rows], ["b", "a"])
            self.assertEqual([r["pool_id"] for r in rows], [pool_id(p) for p in pools])
            self.assertEqual(rows[0]["correct"], [1, 0, 0, 0] * 4)
            with self.assertRaisesRegex(ValueError, "differ"):
                grade_split(root, refs[:1], lambda a, b: a == b, io.BytesIO())

    def test_prepared_test_features_must_use_training_scorers(self):
        import subprocess
        import sys
        import torch
        from fit import feature_sources
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(feature_sources(root), {})
            for head in ("qwen_prm", "granite_prm"):
                (root / head).mkdir()
                stamp = {"format": 1, "head": head, "action": "score", "weights_and_tokenizer_sha256": "a" * 64}
                (root / head / ".run").write_text(json.dumps(stamp))
            torch.save({"feature_sources": feature_sources(root)}, root / "fit.pt")
            stamp["weights_and_tokenizer_sha256"] = "b" * 64
            (root / "granite_prm" / ".run").write_text(json.dumps(stamp))
            child = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("fit.py")),
                                    "evaluate", "--test", str(root / "data.jsonl"), "--features", str(root),
                                    "--checkpoint", str(root / "fit.pt"), "--output", str(root / "out.jsonl")],
                                   text=True, capture_output=True)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn("Evaluation PRM snapshots or feature formats differ", child.stderr)
            self.assertFalse((root / "out.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
