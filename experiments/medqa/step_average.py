"""Replay equal-weight step fusion from the two frozen PRMs' step probabilities."""
import gzip
import json
import math
from pathlib import Path
from statistics import fmean, pstdev

DATA = Path(__file__).resolve().parent / "data"


def questions(split):
    with gzip.open(DATA / f"copr_{split}_step_scores.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def logit(value):
    value = min(1 - 1e-6, max(1e-6, value))
    return math.log(value) - math.log1p(-value)


def training_statistics():
    stats = []
    for field in ("correctness_steps", "progress_steps"):
        values = [logit(p) for row in questions("train") for candidate in row[field] for p in candidate]
        stats.append((fmean(values), pstdev(values) + 1e-6))
    return stats


def trajectory_value(left, right, stats, tau=0.3):
    if len(left) != len(right) or not left:
        raise ValueError("Step sequences must be nonempty and aligned")
    (lm, ls), (rm, rs) = stats
    steps = [(0.5 * (logit(a) - lm) / ls + 0.5 * (logit(b) - rm) / rs) for a, b in zip(left, right)]
    lo = min(steps)
    weights = [math.exp(-(v - lo) / tau) for v in steps]
    return sum(w * v for w, v in zip(weights, steps)) / sum(weights)


def main():
    stats = training_statistics()
    hits = n = 0
    for row in questions("test"):
        arrays = (row["candidate_ids"], row["correct"], row["correctness_steps"], row["progress_steps"])
        if any(len(values) != 32 for values in arrays) or row["candidate_ids"] != list(range(32)):
            raise ValueError("Expected 32 aligned and ordered test candidates")
        scores = [trajectory_value(a, b, stats) for a, b in zip(*arrays[2:])]
        winner = max(range(len(scores)), key=scores.__getitem__)
        hits += row["correct"][winner]
        n += 1
    print(f"Correctness + Progress | equal-weight step fusion: {hits}/{n} = {hits/n:.4f}")


if __name__ == "__main__":
    main()
