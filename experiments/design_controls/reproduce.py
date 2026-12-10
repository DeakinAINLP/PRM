"""Recompute both design comparisons in Figure 2b."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data"


def read_csv(name):
    path = DATA / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def paired_designs():
    pairs = defaultdict(dict)
    for row in read_csv("paired_design_accuracy.csv"):
        pair = (row["head1"], int(row["head1_seed"]), row["head2"], int(row["head2_seed"]))
        seed = int(row["fuser_seed"])
        if seed in pairs[pair]:
            raise ValueError(f"Repeated design pair and fusion seed: {pair}, {seed}")
        pairs[pair][seed] = float(row["selection_accuracy"])
    if len(pairs) != 6 or any(set(x) != set(range(4)) for x in pairs.values()):
        raise ValueError("Expected six pairs, each with four fusion seeds")
    same = [mean(values.values()) for (a, _, b, _), values in pairs.items() if a == b]
    mixed = [mean(values.values()) for (a, _, b, _), values in pairs.items() if a != b]
    if len(same) != 2 or len(mixed) != 4:
        raise ValueError("Expected two same-design and four mixed-design pairs")
    return mean(same), mean(mixed)


def teacher_scope():
    rows = read_csv("teacher_scope_test.csv.gz")
    by_condition = defaultdict(dict)
    for row in rows:
        key = (int(row["student_seed"]), row["teacher_view"])
        group = int(row["group"])
        if group in by_condition[key]:
            raise ValueError("Repeated question group")
        by_condition[key][group] = row
    conditions = [(s, v) for s in (42, 43) for v in ("prefix", "full")]
    group_ids = range(1273)
    if set(conditions) != set(by_condition) or any(
        set(by_condition[c]) != set(group_ids) for c in conditions
    ):
        raise ValueError("Incomplete matched question groups")

    qids = [int(by_condition[conditions[0]][g]["question_id"]) for g in group_ids]
    if set(qids) != set(group_ids) or any(
        int(by_condition[c][g]["question_id"]) != qids[g] for c in conditions for g in group_ids
    ):
        raise ValueError("Question identities differ across paired teacher-view rows")

    scores = {}
    for view in ("prefix", "full"):
        selected = [row for seed in (42, 43) for row in by_condition[(seed, view)].values()]
        scores[view] = {key: mean(float(r[key]) for r in selected)
                        for key in ("rho_correctness", "rho_medprm", "student_hit", "rank_fusion_hit")}
    interactions = []
    for group in group_ids:
        gaps = {}
        for view in ("prefix", "full"):
            seeds = [by_condition[(seed, view)][group] for seed in (42, 43)]
            gaps[view] = mean(float(r["rho_medprm"]) - float(r["rho_correctness"]) for r in seeds)
        interactions.append(gaps["full"] - gaps["prefix"])
    return scores, interactions


def resampled_interval(interactions):
    """Two-comparison Bonferroni interval; group IDs encode the original draw order."""
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install NumPy to run --bootstrap (python -m pip install numpy).") from exc
    values = np.array(interactions)
    rng = np.random.default_rng(20261026)
    draws = []
    for start in range(0, 20000, 128):
        count = min(128, 20000 - start)
        take = rng.integers(0, len(values), size=(count, len(values)))
        draws.extend(values[take].mean(axis=1))
    return np.quantile(draws, [0.0125, 0.9875])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true",
                        help="also recompute the teacher-view adjusted 95%% interval (NumPy)")
    args = parser.parse_args()
    summary = read_csv("nine_prm_pairs.csv")
    intervals = json.loads((DATA / "published_intervals.json").read_text())
    rhos = [float(r["mean_spearman"]) for r in summary]
    print(f"Figure 2a | {len(rhos)} archived pair correlations: "
          f"min {min(rhos):.2f}, median {median(rhos):.2f}, max {max(rhos):.2f}")
    same, mixed = paired_designs()
    print(f"Figure 2b | Two instances of one design {same:.3f}; "
          f"Correctness + Progress {mixed:.3f}; difference {100*(mixed-same):+.1f} pp")
    scores, interactions = teacher_scope()
    for view, row in scores.items():
        print(f"Teacher sees {view:6} | correlation with Correctness {row['rho_correctness']:.3f}, "
              f"with MedPRM {row['rho_medprm']:.3f}; rank fusion accuracy {row['rank_fusion_hit']:.4f}")
    print(f"Change in (MedPRM correlation minus Correctness correlation): {mean(interactions):+.4f}")
    if args.bootstrap:
        lo, hi = resampled_interval(interactions)
        target = intervals["teacher_interaction"]["family95"]
        if max(abs(lo - target[0]), abs(hi - target[1])) > 1e-10:
            raise ValueError("Teacher-view bootstrap differs from the published interval")
        print(f"Adjusted 95% interval (20,000 matched question-group draws): [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
