"""Recompute MedQA fusion results from the public question-level outcomes."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "data"
ORIGINAL_PAIRS = ("Ro+Co", "Co+Pr", "Pr+Mp", "Co+Mp", "Ro+Pr")
DISJOINT_PAIRS = ("Co+Mp", "Co+Pr", "Pr+Mp", "Co+Lk", "Lk+Mp", "Lk+Pr", "Co+Pr+Mp")
CELLS = (
    "step_fixed", "step_gating", "step_residual",
    "trajectory_fixed", "trajectory_gating", "trajectory_residual",
)


def read_rows(filename):
    path = DATA / filename
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mean_column(rows, name):
    return mean(float(row[name]) for row in rows)


def verify_panel(rows, n_questions, seeds=None):
    """Require every question once per run; a missing seed must not change a mean."""
    identifiers = [int(row["question_id"]) for row in rows]
    if seeds is None:
        if len(identifiers) != n_questions or len(set(identifiers)) != n_questions:
            raise ValueError("Incomplete or repeated questions")
    else:
        by_seed = defaultdict(list)
        for row in rows:
            by_seed[int(row["seed"])].append(int(row["question_id"]))
        expected = set(range(n_questions))
        if set(by_seed) != set(seeds) or any(
            len(ids) != n_questions or set(ids) != expected for ids in by_seed.values()
        ):
            raise ValueError("Each fuser seed must cover the entire test set")


def original_results():
    predictions = defaultdict(list)
    training = defaultdict(list)
    for row in read_rows("original_test.csv.gz"):
        predictions[row["pair"]].append(row)
    for row in read_rows("original_training_cv.csv"):
        training[row["pair"]].append(row)

    table, decomposition = {}, {}
    for pair in ORIGINAL_PAIRS:
        rows = predictions[pair]
        verify_panel(rows, 1273, range(4))
        cv_rows = training[pair]
        if sorted(int(row["seed"]) for row in cv_rows) != list(range(4)):
            raise ValueError(f"Expected four distinct training seeds for {pair}")
        cv = {cell: mean_column(cv_rows, cell) for cell in CELLS}
        first = mean_column(rows, "head1_hit")
        second = mean_column(rows, "head2_hit")
        reference = "head1_hit" if first >= second else "head2_hit"
        only_one = both_wrong = both_right = headroom = 0
        for row in rows:
            n_right = int(row["head1_hit"]) + int(row["head2_hit"])
            change = int(row["step_residual"]) - int(row[reference])
            if n_right == 1:
                only_one += change
                headroom += 1 - int(row[reference])
            elif n_right == 0:
                both_wrong += change
            else:
                both_right += change
        per_point = 100 / len(rows)
        table[pair] = {
            "stronger": max(first, second),
            **{cell: mean_column(rows, cell) for cell in CELLS},
            "headroom_pp": headroom * per_point,
            "cv_choice": max(cv, key=cv.get),
        }
        components = [only_one * per_point, both_wrong * per_point, both_right * per_point]
        decomposition[pair] = {
            **dict(zip(("one_correct_pp", "both_wrong_pp", "both_correct_pp"), components)),
            "net_gain_pp": sum(components),
        }
        direct_gain = 100 * (table[pair]["step_residual"] - max(first, second))
        if abs(sum(components) - direct_gain) > 1e-10:
            raise ValueError(f"Gain decomposition failed for {pair}")

    example = sorted(
        (r for r in predictions["Co+Pr"] if int(r["question_id"]) == 114),
        key=lambda r: int(r["seed"]),
    )
    first = example[0]
    return table, decomposition, {
        "question_id": 114,
        "correctness_candidate": int(first["head1_candidate"]),
        "correctness_hit": int(first["head1_hit"]),
        "progress_candidate": int(first["head2_candidate"]),
        "progress_hit": int(first["head2_hit"]),
        "step_residual_hits_seeds_0_to_3": [int(r["step_residual"]) for r in example],
    }


def disjoint_results():
    oof = read_rows("disjoint_train_oof.csv.gz")
    test = read_rows("disjoint_test.csv.gz")
    matched = read_rows("disjoint_matched_test.csv.gz")
    verify_panel(oof, 750)
    verify_panel(test, 1273)
    verify_panel(matched, 1273, range(4))
    if {int(row["fold"]) for row in oof} != set(range(5)):
        raise ValueError("Five cross-validation folds required")
    options = [key for key in oof[0] if key.endswith((".score", ".rank"))]
    # Select on training folds, prefer standardized scores to ranks on ties.
    oof_hits = {option: sum(int(r[option]) for r in oof) for option in options}
    full_names = {"Co": "correctness", "Lk": "likelihood", "Mp": "medprm", "Pr": "progress"}

    def selection_key(option):
        pair, representation = option.split(".")
        lexical_pair = sorted(full_names[head] for head in pair.split("+"))
        return -oof_hits[option], representation == "rank", lexical_pair

    selected = min(options, key=selection_key)
    result = {}
    for pair in DISJOINT_PAIRS:
        fixed = matched if pair.count("+") == 2 else test
        learned = pair + ".residual"
        result[pair] = {
            "stronger": max(mean_column(test, head) for head in pair.split("+")),
            "score_average": mean_column(fixed, pair + ".score"),
            "rank_average": mean_column(fixed, pair + ".rank"),
            "learned_residual": mean_column(matched, learned) if learned in matched[0] else None,
        }
    return result, {"method": selected, "out_of_fold_accuracy": oof_hits[selected] / len(oof)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit full-precision results")
    args = parser.parse_args()
    original, gains, example = original_results()
    disjoint, selected = disjoint_results()
    if args.json:
        print(json.dumps({"table3a": original, "figure3": gains, "example": example,
                          "table3b": disjoint, "training_selection": selected}, indent=2))
        return

    print("Table 3a | Selection accuracy on 1,273 questions (mean of four seeds)")
    print(f"{' ':20}" + " ".join(f"{p:>7}" for p in ORIGINAL_PAIRS))
    for cell in ("stronger", *CELLS):
        print(f"{cell:20}" + " ".join(f"{original[p][cell]:7.3f}" for p in ORIGINAL_PAIRS))
    print(f"{'headroom (pp)':20}" + " ".join(f"{original[p]['headroom_pp']:7.1f}" for p in ORIGINAL_PAIRS))
    print("Training CV choices:", ", ".join(f"{p} {original[p]['cv_choice']}" for p in ORIGINAL_PAIRS))
    print("\nFigure 3 | Contributions in percentage points of all test questions")
    print("pair         one correct   both wrong   both correct   net gain")
    for pair, parts in gains.items():
        print(f"{pair:8}" + "".join(f"{x:+13.1f}" for x in parts.values()))

    print("\nTable 3b | PRM training separated by question from fuser selection")
    print("pair          stronger     score      rank    learned")
    for pair, values in disjoint.items():
        formatted = " ".join(f"{v:9.3f}" if v is not None else f"{'--':>9}" for v in values.values())
        print(f"{pair:11}{formatted}")
    print(f"Training-only choice: {selected['method']} ({selected['out_of_fold_accuracy']:.3f} out of fold)")
    print(f"Question 114 | Correctness picked {example['correctness_candidate']} "
          f"(hit={example['correctness_hit']}); Progress picked {example['progress_candidate']} "
          f"(hit={example['progress_hit']}); fusion hits {example['step_residual_hits_seeds_0_to_3']}")


if __name__ == "__main__":
    main()
