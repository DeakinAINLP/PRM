"""Recompute Figure 2a and Table 2 from native, trajectory-level MedQA scores."""
import csv
import gzip
from itertools import combinations
import math
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
HEADS = ("Confidence", "Implicit", "Correctness", "Progress", "Likelihood",
         "MedPRM", "Generative", "Rollout", "Tree")


def load_pool(path, heads=HEADS, questions=1273, candidates=32):
    """Index scores by candidate ID so an argmax tie always picks the earliest slot."""
    scores = np.empty((len(heads), questions, candidates), dtype=np.float64)
    labels = np.zeros((questions, candidates), dtype=bool)
    seen = np.zeros_like(labels)
    required = {"question_id", "candidate_id", "correct", *heads}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        if not rows.fieldnames or set(rows.fieldnames) != required or len(rows.fieldnames) != len(required):
            raise ValueError("native score columns must identify the pool, outcome and each PRM exactly once")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"malformed native score row on line {rows.line_num}")
            q, slot = int(row["question_id"]), int(row["candidate_id"])
            if not (0 <= q < questions and 0 <= slot < candidates) or seen[q, slot]:
                raise ValueError(f"duplicate or out-of-range native score at question {q}, slot {slot}")
            if row["correct"] not in ("0", "1"):
                raise ValueError(f"invalid native score record at question {q}, slot {slot}")
            labels[q, slot] = row["correct"] == "1"
            scores[:, q, slot] = [float(row[head]) for head in heads]
            seen[q, slot] = True
    if not seen.all():
        raise ValueError(f"native score pool is missing {np.count_nonzero(~seen)} candidate slots")
    if not np.isfinite(scores).all():
        raise ValueError("native scores must be finite")
    return scores, labels


def summarize(scores, labels, heads=HEADS):
    """Compute all accuracies, AUCs, correlations and error shares in fraction units."""
    n_correct = labels.sum(axis=1)
    n_wrong = labels.shape[1] - n_correct
    mixed = (n_correct > 0) & (n_wrong > 0)
    if not mixed.any():
        raise ValueError("no question has both correct and incorrect candidates for conditional AUC")
    norm, centered, hits, singles = {}, {}, {}, {}
    for head, values in zip(heads, scores):
        # The midrank is halfway between the first and last ranks in a tie.
        x, y = values[:, :, None], values[:, None, :]
        ranks = (1 + (x > y).sum(axis=2) + (x >= y).sum(axis=2)) / 2
        centered[head] = ranks - ranks.mean(axis=1, keepdims=True)
        norm[head] = np.linalg.norm(centered[head], axis=1)
        hits[head] = labels[np.arange(len(labels)), values.argmax(axis=1)]
        rank_sum = (ranks * labels).sum(axis=1)
        wins = rank_sum - n_correct * (n_correct + 1) / 2
        auc = (wins[mixed] / (n_correct[mixed] * n_wrong[mixed])).mean()
        singles[head] = {"selection_accuracy": float(hits[head].mean()), "conditional_auc": float(auc)}

    pairs = []
    for a, b in combinations(heads, 2):
        divisor = norm[a] * norm[b]
        valid = divisor > 0
        if not valid.any():
            raise ValueError(f"no question has nonconstant scores for both {a} and {b}")
        covariance = (centered[a] * centered[b]).sum(axis=1)
        rho = (covariance[valid] / divisor[valid]).mean()
        either = hits[a] | hits[b]
        oracle = float(either.mean())
        stronger = max(singles[a]["selection_accuracy"], singles[b]["selection_accuracy"])
        pairs.append({"prm1": a, "prm2": b, "mean_spearman": float(rho),
                      "both_wrong": float((~either).mean()), "pair_oracle": oracle,
                      "headroom": oracle - stronger})
    return singles, pairs


def check_reference(path, results, keys, metrics):
    with path.open(encoding="utf-8", newline="") as source:
        references = list(csv.DictReader(source))
    expected_keys = {tuple(row[k] for k in keys) for row in references}
    if len(references) != len(results) or expected_keys != set(results):
        raise ValueError(f"{path.name}: method identities differ from the computed results")
    for row in references:
        key = tuple(row[k] for k in keys)
        for metric in metrics:
            if not math.isclose(results[key][metric], float(row[metric]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{path.name}: {metric} for {key} differs from the archived statistic")


def verify_native():
    """Verify 9 × 2 single-head and 36 × 4 pair statistics; return fresh pair rows."""
    scores, labels = load_pool(DATA / "native_scores.csv.gz")
    singles, pairs = summarize(scores, labels)
    check_reference(DATA.parent.parent / "medqa" / "data" / "single_prm_metrics.csv",
                    {(head,): row for head, row in singles.items()}, ("prm",),
                    ("selection_accuracy", "conditional_auc"))
    check_reference(DATA / "nine_prm_pairs.csv", {(r["prm1"], r["prm2"]): r for r in pairs},
                    ("prm1", "prm2"), ("mean_spearman", "both_wrong", "pair_oracle", "headroom"))
    return pairs
