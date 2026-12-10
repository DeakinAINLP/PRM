"""Read one question with its shared, ordered candidate pool per JSON line."""
import gzip
import json
import math
from pathlib import Path


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"expected a finite numeric score, got {value!r}")
    return float(value)


def identifier(record, key):
    value = record[key]
    if isinstance(value, bool) or not isinstance(value, (int, str)) or value == "":
        raise ValueError(f"{key} must be a nonempty string or an integer")
    return value


def read_questions(path, *, require_labels=True):
    questions = []
    question_ids = set()
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                qid = identifier(row, "question_id")
                if qid in question_ids:
                    raise ValueError(f"duplicate question_id {qid!r}")
                question_ids.add(qid)
                candidates = row["candidates"]
                if not isinstance(candidates, list) or len(candidates) < 2:
                    raise ValueError("each question needs at least two candidates")
                ids = [identifier(c, "candidate_id") for c in candidates]
                if len(set(ids)) != len(ids):
                    raise ValueError(f"duplicate candidate_id in question {qid!r}")
                for candidate in candidates:
                    if require_labels or "correct" in candidate:
                        if type(candidate.get("correct")) not in (int, bool) or candidate["correct"] not in (0, 1):
                            raise ValueError("correct must be 0 or 1")
                questions.append(row)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error
    if not questions:
        raise ValueError(f"{path} contains no questions")
    return questions


def logit(probability):
    value = number(probability)
    if not 0 <= value <= 1:
        raise ValueError("step probabilities must be in [0, 1]")
    value = min(1 - 1e-6, max(1e-6, value))
    return math.log(value) - math.log1p(-value)


def aggregate(values, mode):
    if mode == "min":
        return min(values)
    if mode == "skip_last_mean" and len(values) > 1:
        values = values[:-1]
    return sum(values) / len(values)
