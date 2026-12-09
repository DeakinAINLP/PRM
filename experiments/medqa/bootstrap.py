"""Replay the paired, family-adjusted intervals for the Table 3b experiments."""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from reproduce import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write all comparisons as CSV")
    args = parser.parse_args()
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("This optional replay uses NumPy: python -m pip install numpy") from exc

    systems = defaultdict(dict)
    groups = {}
    for row in read_rows("test_groups.csv.gz"):
        qid = int(row["question_id"])
        groups[qid] = int(row["group"])
        systems["Co+Pr+Mp.step_equal"][qid] = int(row["Co+Pr+Mp.step_equal"])
    for row in read_rows("disjoint_test.csv.gz"):
        qid = int(row["question_id"])
        for name, value in row.items():
            if name != "question_id":
                systems[name][qid] = int(value)
    per_seed = defaultdict(lambda: defaultdict(list))
    for row in read_rows("disjoint_matched_test.csv.gz"):
        qid = int(row["question_id"])
        for name, value in row.items():
            if name not in ("question_id", "seed"):
                per_seed[name][qid].append(int(value))
    for name, per_question in per_seed.items():
        systems[name] = {qid: sum(hits) / len(hits) for qid, hits in per_question.items()}

    # All 1,273 normalized test-question groups contain exactly one question.
    if set(groups.values()) != set(range(1273)) or len(groups) != 1273:
        raise ValueError("Unexpected test-group composition")
    qids = sorted(groups, key=groups.get)
    definitions = read_rows("comparison_families.csv")
    results = []
    for experiment, seed in (("pair_selection", 20261019), ("matched_networks", 20261025)):
        comparisons = [r for r in definitions if r["experiment"] == experiment]
        diffs = np.array([[systems[r["left"]][q] - systems[r["right"]][q]
                           for r in comparisons] for q in qids])
        draws = np.empty((20000, len(comparisons)))
        rng = random.Random(seed)
        for start in range(0, 20000, 128):
            count = min(128, 20000 - start)
            weights = np.array([np.bincount(rng.choices(range(1273), k=1273), minlength=1273)
                                for _ in range(count)])
            draws[start:start + count] = 100 * np.einsum("bg,gi->bi", weights, diffs) / 1273
        estimates = 100 * diffs.mean(axis=0)
        for idx, row in enumerate(comparisons):
            tail = 0.025 / int(row["family_size"])
            lo, hi = np.quantile(draws[:, idx], [tail, 1 - tail])
            observed = np.array([estimates[idx], lo, hi])
            reference = [float(row[k]) for k in ("delta_pp", "ci_low_pp", "ci_high_pp")]
            if not np.allclose(observed, reference, atol=1e-9, rtol=0):
                raise ValueError(f"Interval mismatch: {row['family']}, {row['left']} vs {row['right']}")
            results.append({**row, "delta_pp": estimates[idx], "ci_low_pp": lo, "ci_high_pp": hi})
        print(f"{experiment}: verified {len(comparisons)} intervals against the published analysis.")
    if args.output is not None:
        with args.output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
