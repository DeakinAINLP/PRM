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


def run_key(row):
    return (row["head1"], int(row["head1_seed"]), row["head2"], int(row["head2_seed"]),
            int(row["fuser_seed"]))


def design_outcomes():
    """Compare 24 fitted systems on the same questions, preserving the paired outcomes."""
    with gzip.open(DATA / "native_scores.csv.gz", "rt", newline="") as source:
        labels = {(int(r["question_id"]), int(r["candidate_id"])): int(r["correct"])
                  for r in csv.DictReader(source)}
    questions = range(1273)
    pairs = [("Correctness", 42, "Correctness", 43), ("Progress", 42, "Progress", 43)]
    pairs.extend(("Correctness", a, "Progress", b) for a in (42, 43) for b in (42, 43))
    runs = {(*pair, seed): {} for pair in pairs for seed in range(4)}
    for row in read_csv("design_predictions.csv.gz"):
        key = run_key(row)
        qid, selected, hit = (int(row[k]) for k in ("question_id", "selected_id", "hit"))
        if key not in runs or qid in runs[key]:
            raise ValueError(f"Unexpected or repeated design prediction: {key}, question {qid}")
        if hit not in (0, 1) or labels.get((qid, selected)) != hit:
            raise ValueError(f"Selected candidate and recorded outcome disagree: {key}, question {qid}")
        runs[key][qid] = hit
    reference = read_csv("paired_design_accuracy.csv")
    if len(reference) != len(runs) or {run_key(r) for r in reference} != set(runs):
        raise ValueError("The reference table must cover all 24 fitted systems")
    for row in reference:
        key = run_key(row)
        hits = runs[key]
        if hits.keys() != set(questions) or abs(mean(hits.values()) - float(row["selection_accuracy"])) > 1e-12:
            raise ValueError(f"Incomplete predictions or incorrect selection accuracy: {key}")
    same = [hits for (a, _, b, _, _), hits in runs.items() if a == b]
    mixed = [hits for (a, _, b, _, _), hits in runs.items() if a != b]
    same_by_q = [mean(h[q] for h in same) for q in questions]
    mixed_by_q = [mean(h[q] for h in mixed) for q in questions]
    return mean(same_by_q), mean(mixed_by_q), [m - s for s, m in zip(same_by_q, mixed_by_q)]


def paired_designs():
    same, mixed, _ = design_outcomes()
    return same, mixed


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


def resampled_interval(differences, draws, seed, quantiles):
    """Paired bootstrap; input order, generator and quantiles follow each experiment."""
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install NumPy to run --bootstrap (python -m pip install numpy).") from exc
    values = np.array(differences)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, draws, 100):
        count = min(100, draws - start)
        take = rng.integers(0, len(values), size=(count, len(values)))
        estimates.extend(values[take].mean(axis=1))
    return np.quantile(estimates, quantiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-records", action="store_true",
                        help="recompute all 36 pair comparisons from native candidate scores (NumPy)")
    parser.add_argument("--bootstrap", action="store_true",
                        help="also recompute both design-control intervals (NumPy)")
    args = parser.parse_args()
    if args.from_records:
        from native_scores import verify_native
        summary = verify_native()
    else:
        summary = read_csv("nine_prm_pairs.csv")
    intervals = json.loads((DATA / "published_intervals.json").read_text())
    rhos = [float(r["mean_spearman"]) for r in summary]
    origin = "recomputed" if args.from_records else "archived"
    print(f"Figure 2a | {len(rhos)} {origin} pair correlations: "
          f"min {min(rhos):.2f}, median {median(rhos):.2f}, max {max(rhos):.2f}")
    same, mixed, differences = design_outcomes()
    print(f"Figure 2b | Two instances of one design {same:.3f}; "
          f"Correctness + Progress {mixed:.3f}; difference {100*(mixed-same):+.1f} pp")
    scores, interactions = teacher_scope()
    for view, row in scores.items():
        print(f"Teacher sees {view:6} | correlation with Correctness {row['rho_correctness']:.3f}, "
              f"with MedPRM {row['rho_medprm']:.3f}; rank fusion accuracy {row['rank_fusion_hit']:.4f}")
    print(f"Change in (MedPRM correlation minus Correctness correlation): {mean(interactions):+.4f}")
    if args.bootstrap:
        design = intervals["design_accuracy_difference"]
        lo, hi = resampled_interval(differences, design["draws"], design["seed"], [0.025, 0.975])
        if max(abs(lo - design["ci95"][0]), abs(hi - design["ci95"][1])) > 1e-10:
            raise ValueError("Design-pair bootstrap differs from the published interval")
        print(f"Mixed minus same design | paired 95% CI: [{100*lo:.3f}, {100*hi:.3f}] pp")
        teacher = intervals["teacher_interaction"]
        lo, hi = resampled_interval(interactions, teacher["draws"], teacher["seed"], [0.0125, 0.9875])
        target = intervals["teacher_interaction"]["family95"]
        if max(abs(lo - target[0]), abs(hi - target[1])) > 1e-10:
            raise ValueError("Teacher-view bootstrap differs from the published interval")
        print(f"Adjusted 95% interval (20,000 matched question-group draws): [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
