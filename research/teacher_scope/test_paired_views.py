"""Checks for the controlled intervention, using an invented trajectory."""
import copy
import json
import unittest

from paired_views import EXAMPLE, epoch_order, render_views, target_from_response


class PairedTeacherViews(unittest.TestCase):
    def test_only_later_text_differs(self):
        prefix, full = [
            copy.deepcopy(render_views(**EXAMPLE)[k]) for k in ("prefix", "full")
        ]
        before = prefix["messages"][1]["content"].split("\nDATA:\n")
        after = full["messages"][1]["content"].split("\nDATA:\n")
        self.assertEqual(before[0], after[0])
        left, right = json.loads(before[1]), json.loads(after[1])
        self.assertEqual(left.pop("subsequent_steps"), [])
        self.assertEqual(right.pop("subsequent_steps"), EXAMPLE["steps"][2:])
        self.assertEqual(left, right)
        prefix["messages"][1]["content"] = full["messages"][1]["content"]
        self.assertEqual(prefix, full)

    def test_student_input_is_invariant_to_future(self):
        original = render_views(**EXAMPLE)
        new = render_views(**dict(EXAMPLE, steps=EXAMPLE["steps"][:2] + ["A different continuation."]))
        self.assertEqual(original["student_input"], new["student_input"])
        self.assertEqual(original["prefix"], new["prefix"])
        self.assertNotEqual(original["full"], new["full"])

    def test_terminal_requests_identical(self):
        views = render_views(**dict(EXAMPLE, current_step=len(EXAMPLE["steps"])))
        self.assertEqual(views["prefix"], views["full"])

    def test_three_targets_and_missing_label(self):
        for label, target in (("PROG", 1), ("NEUT", .5), ("REG", 0)):
            self.assertEqual(target_from_response(json.dumps({"label": label})), target)
        with self.assertRaises(ValueError):
            target_from_response('{"label":"unknown"}')

    def test_epoch_order(self):
        first = epoch_order(64, 42, 1)
        self.assertEqual(sorted(first), list(range(64)))
        self.assertEqual(first, epoch_order(64, 42, 1))
        self.assertNotEqual(first, epoch_order(64, 42, 2))


if __name__ == "__main__":
    unittest.main()
