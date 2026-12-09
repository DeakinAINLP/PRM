"""Convert the bundled Correctness/Progress step score arrays to the public input format."""
import argparse
import gzip
import json
from pathlib import Path
import sys

from prm_complementarity.data import aggregate, logit

DATA = Path(__file__).resolve().parents[1] / "experiments" / "medqa" / "data"


def convert(row, split):
    candidates = []
    arrays = [row[key] for key in ("candidate_ids", "correct", "correctness_steps", "progress_steps")]
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("misaligned candidate lists")
    for slot, (trajectory, correct, left, right) in enumerate(zip(*arrays)):
        # Each cache follows the common scored prefix of the two PRMs.
        n = min(len(left), len(right))
        if not n:
            raise ValueError("missing step probabilities")
        left, right = left[:n], right[:n]
        candidates.append({
            "candidate_id": slot, "trajectory_id": trajectory, "correct": correct,
            "scores": {"Correctness": aggregate([logit(p) for p in left], "skip_last_mean"),
                       "Progress": aggregate([logit(p) for p in right], "min")},
            "steps": [{"probabilities": {"Correctness": a, "Progress": b}} for a, b in zip(left, right)],
        })
    result = {"question_id": f"medqa-{split}-{row['question_id']}", "candidates": candidates}
    if split == "train":
        result["fold"] = row["fold"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--question", type=int, help="export just this question ID within the split")
    args = parser.parse_args()
    count = 0
    with gzip.open(DATA / f"copr_{args.split}_step_scores.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if args.question is None or row["question_id"] == args.question:
                print(json.dumps(convert(row, args.split), separators=(",", ":")), file=sys.stdout)
                count += 1
    if not count:
        parser.error("question ID not found in the selected split")


if __name__ == "__main__":
    main()
