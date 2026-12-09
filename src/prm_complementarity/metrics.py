"""Question-wise ranking and selection on two aligned trajectory scores."""
import math
import struct
from statistics import fmean, pstdev

from .data import number


def midranks(values):
    """Ascending ranks 1..N, with the mean rank assigned to tied values."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end + 1) / 2
        for i in order[start:end]:
            ranks[i] = rank
        start = end
    return ranks


def spearman(left, right):
    """Per-question rank correlation, undefined for a constant score vector."""
    a, b = midranks(left), midranks(right)
    ma, mb = fmean(a), fmean(b)
    va = sum((v - ma) ** 2 for v in a)
    vb = sum((v - mb) ** 2 for v in b)
    if not va or not vb:
        return None
    return sum((u - ma) * (v - mb) for u, v in zip(a, b)) / math.sqrt(va * vb)


def conditional_auc(scores, labels):
    """Credit the midrank rule for ties on questions containing both outcomes."""
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    rank_sum = sum(rank for rank, label in zip(midranks(scores), labels) if label)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def candidate_scores(row, head):
    try:
        return [number(c["scores"][head]) for c in row["candidates"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"question {row['question_id']!r}: invalid trajectory score for {head!r}") from error


def fit_scale(train, heads):
    stats = {}
    for head in heads:
        scores = [s for q in train for s in candidate_scores(q, head)]
        stats[head] = (fmean(scores), pstdev(scores) + 1e-6)
    return stats


def representation(values, scale):
    if scale is None:
        return [f32(2 * (r - 1) / (len(values) - 1) - 1) for r in midranks(values)]
    mean, sd = map(f32, scale)
    return [f32(f32(f32(x) - mean) / sd) for x in values]


def compare(questions, heads, scale=None):
    """Summarize two scorers and their equal rank or standardized-score average."""
    a, b = heads
    if a == b:
        raise ValueError("select two different head names")
    n = len(questions)
    if not n:
        raise ValueError("at least one question is required")
    hits, correlations = [], []
    auc = {a: [], b: []}
    oracle = 0
    selections = []
    for q in questions:
        candidates = q["candidates"]
        labels = [int(c["correct"]) for c in candidates]
        sa, sb = candidate_scores(q, a), candidate_scores(q, b)
        corr = spearman(sa, sb)
        if corr is not None:
            correlations.append(corr)
        for head, scores in ((a, sa), (b, sb)):
            value = conditional_auc(scores, labels)
            if value is not None:
                auc[head].append(value)
        za = representation(sa, None if scale is None else scale[a])
        zb = representation(sb, None if scale is None else scale[b])
        fused = [f32(f32(0.5 * x) + f32(0.5 * y)) for x, y in zip(za, zb)]
        picks = [max(range(len(s)), key=s.__getitem__) for s in (sa, sb, fused)]
        hits.append([labels[i] for i in picks])
        oracle += int(any(labels))
        selections.append({"question_id": q["question_id"],
                           "member_picks": {a: candidates[picks[0]]["candidate_id"],
                                            b: candidates[picks[1]]["candidate_id"]},
                           "fusion_pick": candidates[picks[2]]["candidate_id"]})

    accuracy = [fmean(hit[i] for hit in hits) for i in range(3)]
    stronger = 0 if accuracy[0] >= accuracy[1] else 1
    counts = {"only_one_correct": 0, "both_wrong": 0, "both_correct": 0}
    deltas = dict.fromkeys(counts, 0)
    for hit in hits:
        group = ("both_wrong", "only_one_correct", "both_correct")[hit[0] + hit[1]]
        counts[group] += 1
        deltas[group] += hit[2] - hit[stronger]
    result = {
        "questions": n, "fusion": "rank_average" if scale is None else "standardized_score_average",
        "member_accuracy": dict(zip(heads, accuracy[:2])), "fusion_accuracy": accuracy[2],
        "stronger_member": heads[stronger], "candidate_pool_oracle": oracle / n,
        "headroom_pp": 100 * sum(h[1 - stronger] and not h[stronger] for h in hits) / n,
        "gain_over_stronger_pp": 100 * (accuracy[2] - accuracy[stronger]),
        "change_by_group_pp": {group: 100 * value / n for group, value in deltas.items()},
        "questions_by_group": counts, "mean_spearman": fmean(correlations) if correlations else None,
        "questions_with_defined_spearman": len(correlations),
        "conditional_auc": {head: fmean(v) if v else None for head, v in auc.items()},
        "questions_with_defined_auc": len(auc[a]),
    }
    return result, selections
