"""Export a pair of MedQA PRMs in the candidate format used by the fusion tools."""
import argparse
from contextlib import ExitStack
import gzip
from itertools import zip_longest
import json
from pathlib import Path

from prm_complementarity.data import aggregate, logit

DATA = Path(__file__).resolve().parents[1] / "experiments" / "medqa" / "data"
HEADS = {
    "Correctness": ("copr_{split}_step_scores", "correctness_steps", "skip_last_mean"),
    "Progress": ("copr_{split}_step_scores", "progress_steps", "min"),
    "MedPRM": ("medprm_rollout_{split}", "medprm_steps", "min"),
    "Rollout": ("medprm_rollout_{split}", "rollout_steps", "min"),
}


def aligned_rows(split, heads):
    filenames = dict.fromkeys(HEADS[h][0].format(split=split) for h in heads)
    identity = ["question_id", "candidate_ids", "correct"] + (["fold"] if split == "train" else [])
    with ExitStack() as stack:
        streams = [stack.enter_context(gzip.open(DATA / (name + ".jsonl.gz"), "rt", encoding="utf-8"))
                   for name in filenames]
        for lines in zip_longest(*streams):
            if None in lines:
                raise ValueError(f"{split}: score files cover different numbers of questions")
            row = json.loads(lines[0])
            for line in lines[1:]:
                other = json.loads(line)
                if any(row[k] != other[k] for k in identity):
                    raise ValueError(f"{split} question {row['question_id']}: score files disagree on slot identity")
                row.update(other)
            yield row


def convert(row, split, heads=("Correctness", "Progress")):
    arrays = [row[key] for key in ("candidate_ids", "correct", HEADS[heads[0]][1], HEADS[heads[1]][1])]
    if len({len(a) for a in arrays}) != 1:
        raise ValueError(f"question {row['question_id']}: misaligned candidate lists")
    candidates = []
    for slot, (trajectory, correct, left, right) in enumerate(zip(*arrays)):
        if not left or len(left) != len(right):
            raise ValueError(f"question {row['question_id']}, slot {slot}: misaligned step probabilities")
        scores = {h: aggregate([logit(p) for p in seq], HEADS[h][2])
                  for h, seq in zip(heads, (left, right))}
        candidates.append({
            "candidate_id": slot, "trajectory_id": trajectory, "correct": correct,
            "scores": scores,
            "steps": [{"probabilities": {heads[0]: a, heads[1]: b}} for a, b in zip(left, right)],
        })
    result = {"question_id": f"medqa-{split}-{row['question_id']}", "candidates": candidates}
    if split == "train":
        result["fold"] = row["fold"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--heads", nargs=2, choices=HEADS, default=["Correctness", "Progress"])
    parser.add_argument("--question", type=int, help="export one question ID within the split")
    args = parser.parse_args()
    if args.heads[0] == args.heads[1]:
        parser.error("select two different PRMs")
    found = False
    for row in aligned_rows(args.split, args.heads):
        if args.question is None or row["question_id"] == args.question:
            print(json.dumps(convert(row, args.split, args.heads), separators=(",", ":")))
            found = True
            if args.question is not None:
                break
    if not found:
        parser.error("question ID not found in the selected split")


if __name__ == "__main__":
    main()
