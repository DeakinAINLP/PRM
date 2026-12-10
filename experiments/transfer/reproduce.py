"""Recompute Table 5 from paired, per-question correctness records."""
import argparse
import csv
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
TASKS = ("pubmedqa", "mmlu", "math500")
SIZES = {"pubmedqa": (500, 500), "mmlu": (1089, 1010), "math500": (500, 500)}
MEMBERS = {
    "pubmedqa": ("correctness", "progress"),
    "mmlu": ("progress", "correctness"),
    "math500": ("qwen", "granite"),
}
SYSTEMS = {
    "Stronger PRM": dict(zip(TASKS, [MEMBERS[t][0] for t in TASKS])),
    "Weaker PRM": dict(zip(TASKS, [MEMBERS[t][1] for t in TASKS])),
    "Majority vote": dict.fromkeys(TASKS, "majority_vote"),
    "Rank average": dict.fromkeys(TASKS, "rank_average"),
    "Fuser from MedQA": dict.fromkeys(TASKS[:2], "source_fuser"),
    "+ target scale": dict.fromkeys(TASKS[:2], "target_scale"),
    "+ target weights": dict.fromkeys(TASKS[:2], "target_weights"),
    "Fuser fit on target": dict.fromkeys(TASKS, "target_fuser"),
}


def load(task):
    with (HERE / "splits" / (task + ".csv")).open(newline="") as f:
        split_rows = list(csv.DictReader(f))
    ids = [r["question_id"] for r in split_rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{task}: duplicate question across splits")
    training_size = {"pubmedqa": 500, "mmlu": 132, "math500": 500}[task]
    expected = {"train": training_size, "test": SIZES[task][0]}
    if task == "math500":
        expected["dev"] = 200
    if Counter(r["split"] for r in split_rows) != expected:
        raise ValueError(f"{task}: incomplete train, development or test split")
    if task != "math500":
        folds = {r["fold"] for r in split_rows if r["split"] == "train"}
        if folds != {"0", "1", "2", "3", "4"} or any(r["fold"] for r in split_rows if r["split"] == "test"):
            raise ValueError(f"{task}: fitting folds must cover the training split only")
    test = {r["question_id"] for r in split_rows if r["split"] == "test"}
    with (HERE / "outcomes" / (task + ".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    size, groups = SIZES[task]
    if len(rows) != size or test != {r["question_id"] for r in rows} or len(test) != size:
        raise ValueError(f"{task}: incomplete or duplicated test records")
    if {int(r["group_id"]) for r in rows} != set(range(groups)):
        raise ValueError(f"{task}: invalid resampling groups")
    for row in rows:
        for name, value in row.items():
            if name not in ("question_id", "group_id") and value not in ("0", "1"):
                raise ValueError(f"{task}: expected a binary hit in column {name}")
    return rows


def columns(rows, method):
    if method in rows[0]:
        return [method]
    names = [f"{method}_{s}" for s in range(4)]
    if any(name not in rows[0] for name in names):
        raise ValueError(f"Missing seed outcomes for {method}")
    return names


def accuracy(rows, method):
    names = columns(rows, method)
    hits = sum(int(row[name]) for row in rows for name in names)
    return Decimal(hits) / (len(rows) * len(names))


def display(value, quantum, signed=False):
    rounded = value.quantize(Decimal(quantum), rounding=ROUND_HALF_UP)
    return format(rounded, "+f" if signed else "f")


def interval(task, rows, np):
    """Replicate the published simultaneous interval for the displayed contrast."""
    groups = SIZES[task][1]
    totals = np.zeros(groups)
    sizes = np.zeros(groups, dtype=int)
    target_columns = columns(rows, "target_fuser")
    for row in rows:
        g = int(row["group_id"])
        hit = sum(int(row[k]) for k in target_columns) / len(target_columns)
        totals[g] += hit - int(row[MEMBERS[task][0]])
        sizes[g] += 1
    if task == "math500":
        family_size = 6
        rng = np.random.RandomState(20261031)
    else:
        family_size = 3
        rng = random.Random(20261025)
    estimates = []
    for _ in range(200):
        if task == "math500":
            choices = rng.randint(0, groups, size=(100, groups))
        else:
            choices = np.array([rng.choices(range(groups), k=groups) for _ in range(100)])
        estimates.extend(100 * totals[choices].sum(axis=1) / sizes[choices].sum(axis=1))
    tail = 0.05 / (2 * family_size)
    return np.quantile(estimates, [tail, 1 - tail])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", action="store_true", help="also run the 20,000-draw paired bootstrap (requires NumPy)")
    parser.add_argument("--seeds", action="store_true", help="print target-fit accuracies separately for each seed")
    args = parser.parse_args()
    if args.intervals:
        try:
            import numpy as np
        except ImportError:
            parser.error("--intervals requires NumPy; install it with 'python -m pip install numpy'")
    data = {task: load(task) for task in TASKS}
    print("| Selector | PubMedQA | MMLU | MATH-500 |")
    print("|:---|---:|---:|---:|")
    for title, methods in SYSTEMS.items():
        cells = [display(accuracy(data[t], methods[t]), "0.001") if t in methods else "—" for t in TASKS]
        print("| " + " | ".join([title] + cells) + " |")
    gains = [100 * (accuracy(data[t], "target_fuser") - accuracy(data[t], MEMBERS[t][0])) for t in TASKS]
    print("| Gain over stronger (pp) | " + " | ".join(display(d, "0.1", signed=True) for d in gains) + " |")
    if args.intervals:
        result = []
        for task in TASKS:
            lo, hi = interval(task, data[task], np)
            result.append("[" + ", ".join(display(Decimal(str(x)), "0.1") for x in (lo, hi)) + "]")
        print("| Adjusted 95% CI (pp) | " + " | ".join(result) + " |")
    if args.seeds:
        print("\nTarget-fit accuracy by seed (0, 1, 2, 3)")
        for task, rows in data.items():
            estimates = [accuracy(rows, f"target_fuser_{s}") for s in range(4)]
            print(task, "  ".join(display(x, "0.0001") for x in estimates))


if __name__ == "__main__":
    main()
