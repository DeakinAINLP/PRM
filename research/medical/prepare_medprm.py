"""Convert upstream Med-PRM solutions and labels to step-supervised training rows."""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from formats import (
    format_input_no_evidence,
    format_input_with_evidence,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("convert_medprm")

KI = "ки"

STEP_PREFIX_RE = re.compile(r"^\s*step\s*\d+\s*[:.)\-–—]\s*", re.IGNORECASE)

def strip_step_prefix(chunk: str) -> str:
    """Remove a leading 'Step N:' / 'Step N.' / 'Step N -' marker from a chunk.

    Robust to case ("step"/"Step"), multi-digit indices ("Step 10"), and variable
    whitespace around the marker. If stripping would EMPTY the chunk (degenerate
    'Step 5:' with no body), keep the ORIGINAL chunk text instead.
    """
    m = STEP_PREFIX_RE.match(chunk)
    if not m:
        return chunk
    stripped = chunk[m.end():].strip()
    if not stripped:
        return chunk
    return stripped

SCHEMA_KEYS = [
    "input_with_evi", "input_no_evi", "y_rag", "mc_label", "v_mc",
    "v_mc_anchor", "he", "sample_weight", "depth", "is_terminal",
    "answer_inferred", "qid",
]

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def build_question_str(question: str, options: list[str]) -> str:
    """Build the [Q] payload: question + 'Options:' block with A./B./... letters.

    Question format:
        <question>\n\nOptions:\n  A. <opt0>\n  B. <opt1>\n  ...

    Returns None if the option list is unusable (empty after dropping blanks, or
    more than 26 real options -> a handful of Med-PRM rows have corrupted,
    empty-string-padded option arrays; those questions are skipped upstream).
    """
    clean_opts = [o for o in options if isinstance(o, str) and o.strip()]
    if not clean_opts or len(clean_opts) > len(LETTERS):
        return None
    opt_lines = "\n".join(
        f"  {LETTERS[i]}. {opt}" for i, opt in enumerate(clean_opts)
    )
    return f"{question.strip()}\n\nOptions:\n{opt_lines}"

def split_steps(processed_solution: str) -> list[str]:
    """Split a Med-PRM 'ки'-delimited solution into clean step texts."""
    chunks = [c.strip() for c in processed_solution.split(KI)]
    return [c for c in chunks if c]

def solution_to_step_records(qid, question_str, evidence, solution, label_field):
    """Yield one per-step record dict per reasoning step of a single solution.

    Returns None (and the caller skips) if the step/label counts do not align.
    """
    labels = solution.get(label_field)
    processed = solution.get("prm_processed_solution", "")
    if not labels or not processed:
        return None

    steps = split_steps(processed)
    if len(steps) != len(labels):
        return None

    steps = [strip_step_prefix(s) for s in steps]

    orm = int(solution.get("orm_label", 0))
    n = len(steps)
    records = []
    for i in range(n):
        depth = i + 1

        prefix = "\n".join(steps[: i + 1])
        target = float(labels[i])
        is_terminal = (i == n - 1)
        rec = {
            "input_with_evi": format_input_with_evidence(question_str, prefix, evidence),
            "input_no_evi": format_input_no_evidence(question_str, prefix),
            "y_rag": target,
            "mc_label": None,
            "v_mc": 0.5,
            "v_mc_anchor": 0.5,
            "he": int(labels[i]),
            "sample_weight": 1.0,
            "depth": depth,
            "is_terminal": is_terminal,
            "answer_inferred": False,
            "qid": int(qid),

            "_orm": orm,
        }
        records.append(rec)
    return records

def _round_robin_by_question(records, budget, rng):
    """Pick up to `budget` records, drawn round-robin across questions.

    Spreads selection across as many distinct questions as possible (coverage)
    before taking a second step from any one question.
    """
    by_q = defaultdict(list)
    for r in records:
        by_q[r["qid"]].append(r)
    qids = list(by_q.keys())
    rng.shuffle(qids)
    for q in qids:
        rng.shuffle(by_q[q])
    picked = []
    cursor = {q: 0 for q in qids}
    exhausted = set()
    while len(picked) < budget and len(exhausted) < len(qids):
        for q in qids:
            if len(picked) >= budget:
                break
            if q in exhausted:
                continue
            idx = cursor[q]
            if idx >= len(by_q[q]):
                exhausted.add(q)
                continue
            picked.append(by_q[q][idx])
            cursor[q] += 1
    return picked

def subsample(all_records, target_steps, rng):
    """Subsample to ~target_steps maximizing question coverage AND ~50/50 labels.

    Med-PRM gemini steps are ~89% label=1, so the 0s are the scarce class.
    Stratified sampling procedure:
      1. Per-class budget = target_steps // 2 each (true 50/50 aim).
      2. If one class has fewer than its half-budget, keep ALL of it and give the
         leftover room to the other class (so we still reach target_steps).
      3. Within each class, select round-robin across questions for max coverage.
    """
    pos = [r for r in all_records if r["y_rag"] >= 0.5]
    neg = [r for r in all_records if r["y_rag"] < 0.5]

    half = target_steps // 2
    neg_budget = min(half, len(neg))
    pos_budget = min(target_steps - neg_budget, len(pos))

    if pos_budget < target_steps - neg_budget:
        neg_budget = min(len(neg), target_steps - pos_budget)

    keep_neg = _round_robin_by_question(neg, neg_budget, rng)
    keep_pos = _round_robin_by_question(pos, pos_budget, rng)

    out = keep_neg + keep_pos
    rng.shuffle(out)
    return out

def validate(out_path, ref_keys=SCHEMA_KEYS):
    """Load the written file and run format + within-Q AUC checks.

    (a) WITHIN-Q LABEL AUC: per solution, min-agg over its step targets;
        AUC of (min-agg vs orm_label). Med-PRM gemini should be ~0.98.
        (We reconstruct solution grouping by (qid, full step sequence) using
        the _orm bookkeeping carried in a sidecar, see note below.)
    (b) FORMAT MATCH: exact key set, [Q]/[PREFIX]/[EVID]/[EVAL] present,
        target in [0,1], non-empty prefix/evidence.
    (c) Print row/question counts, label balance, mean tokens/row, AUC.
    """
    from sklearn.metrics import roc_auc_score

    rows = []
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    assert rows, "output file is empty"

    expected = set(ref_keys)
    n_chars = 0
    for r in rows:
        assert set(r.keys()) == expected, (
            f"key mismatch: got {sorted(r.keys())} expected {sorted(expected)}"
        )
        s = r["input_with_evi"]
        assert s.startswith("[Q]"), "input_with_evi must start with [Q]"
        for tok in ("[PREFIX]", "[EVID]", "[EVAL]"):
            assert tok in s, f"missing {tok} in input_with_evi"

        pre = s.split("[PREFIX]", 1)[1].split("[EVID]", 1)[0].strip()
        assert pre, "empty PREFIX"

        evi = s.split("[EVID]", 1)[1].rsplit("[EVAL]", 1)[0].strip()
        assert evi, "empty EVID"
        assert 0.0 <= float(r["y_rag"]) <= 1.0, f"y_rag out of [0,1]: {r['y_rag']}"
        n_chars += len(s)

    auc = float("nan")
    sidecar = Path(str(out_path) + ".orm")
    if sidecar.exists():
        sol_min, sol_orm = [], []
        with open(sidecar, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                sol_min.append(obj["min_target"])
                sol_orm.append(obj["orm"])
        if len(set(sol_orm)) > 1:
            auc = roc_auc_score(sol_orm, sol_min)

    qids = {r["qid"] for r in rows}
    he1 = sum(1 for r in rows if r["he"] == 1)
    he0 = sum(1 for r in rows if r["he"] == 0)
    mean_tok = (n_chars / 4) / len(rows)
    print("\n" + "=" * 60)
    print("Step-label validation")
    print("=" * 60)
    print(f"  #rows:            {len(rows)}")
    print(f"  #questions:       {len(qids)}")
    print(f"  label balance:    he=0 {he0} ({100*he0/len(rows):.1f}%) | "
          f"he=1 {he1} ({100*he1/len(rows):.1f}%)")
    print(f"  mean tokens/row:  {mean_tok:.0f}  (chars/4 approx)")
    print(f"  within-Q AUC:     {auc:.4f}  (min-agg step targets vs orm_label)")
    print("  FORMAT MATCH:     PASS (keys, [Q]/[PREFIX]/[EVID]/[EVAL], "
          "y_rag in [0,1], non-empty prefix/evidence)")
    print("=" * 60)

    sample = next((r for r in rows if r.get("depth", 1) >= 2), rows[0])
    print("\n" + "=" * 60)
    print(f"FULL SAMPLE ROW (depth={sample['depth']}, y_rag={sample['y_rag']}, "
          f"qid={sample['qid']})")
    print("=" * 60)
    print(sample["input_with_evi"])
    print("=" * 60)
    return auc

def _verify_step_prefix_strip(in_path, label_field, limit):
    """Print 3 before/after step-chunk examples and assert no chunk empties.

    Scans the SAME chunks the converter will process (label-aligned solutions
    only, so the examples reflect real training rows) and reports:
      * 3 before/after pairs of a single step chunk,
      * total chunks scanned, #stripped, #that fell back (would-be-empty).
    """
    examples = []
    n_chunks = 0
    n_stripped = 0
    n_fallback_empty = 0
    n_q = 0
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if limit is not None and n_q >= limit:
                break
            row = json.loads(line)
            n_q += 1
            for sol in row.get("solutions", []):
                labels = sol.get(label_field)
                processed = sol.get("prm_processed_solution", "")
                if not labels or not processed:
                    continue
                steps = split_steps(processed)
                if len(steps) != len(labels):
                    continue
                for c in steps:
                    n_chunks += 1
                    stripped = strip_step_prefix(c)
                    if stripped != c:
                        n_stripped += 1
                        if not stripped.strip():

                            raise AssertionError("strip produced an EMPTY chunk")
                    else:

                        if STEP_PREFIX_RE.match(c):
                            n_fallback_empty += 1
                    if len(examples) < 3 and STEP_PREFIX_RE.match(c) and stripped != c:
                        examples.append((c, stripped))

    print("\n" + "=" * 60)
    print("STEP-PREFIX STRIP VERIFICATION")
    print("=" * 60)
    print(f"  regex: {STEP_PREFIX_RE.pattern!r} (IGNORECASE)")
    print(f"  chunks scanned:   {n_chunks}")
    print(f"  chunks stripped:  {n_stripped} "
          f"({100*n_stripped/max(1,n_chunks):.2f}%)")
    print(f"  empty-after-strip fallbacks (kept original): {n_fallback_empty}")
    for i, (before, after) in enumerate(examples, 1):
        print(f"\n  --- example {i} ---")
        print(f"  BEFORE: {before[:200]!r}")
        print(f"  AFTER : {after[:200]!r}")
    print("=" * 60)

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_path", required=True,
                    help="Med-PRM train jsonl (medprm_train.jsonl)")
    ap.add_argument("--out", dest="out_path", required=True,
                    help="output stage_b_rag.jsonl")
    ap.add_argument("--target_steps", type=int, default=40000)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--label_field", default="prm_gemini_label")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None,
                    help="only read the first N questions (self-test)")
    ap.add_argument("--validate", action="store_true",
                    help="validate the exported step rows")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _verify_step_prefix_strip(in_path, args.label_field, args.limit)

    n_q = 0
    n_sol = 0
    n_sol_skipped_mismatch = 0
    n_q_skipped_noevi = 0
    n_q_skipped_badopts = 0
    all_records = []

    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if args.limit is not None and n_q >= args.limit:
                break
            row = json.loads(line)
            n_q += 1

            qid = row.get("question_id", n_q)
            question_str = build_question_str(row["question"], row["options"])
            if question_str is None:

                n_q_skipped_badopts += 1
                continue
            evidence = row.get("related_docs", [])[: args.top_k]
            if not evidence:

                n_q_skipped_noevi += 1
                continue

            for sol in row.get("solutions", []):
                n_sol += 1
                recs = solution_to_step_records(
                    qid, question_str, evidence, sol, args.label_field
                )
                if recs is None:
                    n_sol_skipped_mismatch += 1
                    continue
                all_records.extend(recs)

    logger.info(f"Read {n_q} questions, {n_sol} solutions.")
    logger.info(f"Skipped {n_q_skipped_badopts} questions (corrupted option array), "
                f"{n_q_skipped_noevi} questions (no evidence).")
    logger.info(f"Skipped {n_sol_skipped_mismatch} solutions "
                f"(step/label count mismatch).")
    logger.info(f"Built {len(all_records)} raw step-records before subsampling.")

    kept = subsample(all_records, args.target_steps, rng)

    sidecar = Path(str(out_path) + ".orm")

    _write_orm_sidecar(all_records, sidecar)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in kept:
            clean = {k: r[k] for k in SCHEMA_KEYS}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    qids = {r["qid"] for r in kept}
    he1 = sum(1 for r in kept if r["he"] == 1)
    he0 = sum(1 for r in kept if r["he"] == 0)
    print("\n" + "=" * 60)
    print("CONVERSION SUMMARY")
    print("=" * 60)
    print(f"  output:           {out_path}")
    print(f"  #rows (steps):    {len(kept)}")
    print(f"  #questions:       {len(qids)}")
    print(f"  label balance:    he=0 {he0} ({100*he0/max(1,len(kept)):.1f}%) | "
          f"he=1 {he1} ({100*he1/max(1,len(kept)):.1f}%)")
    print(f"  top_k evidence:   {args.top_k}")
    print(f"  label_field:      {args.label_field}")
    print(f"  seed:             {args.seed}")
    print("=" * 60)

    if args.validate:
        validate(out_path)

def _write_orm_sidecar(all_records, sidecar_path):
    """Group full (pre-subsample) records into solutions and emit (min,orm).

    A solution = a maximal run within one qid whose depth resets to 1. Since
    records are appended in solution order, we detect a new solution whenever
    depth drops back to 1.
    """
    cur_targets = []
    cur_orm = None
    cur_qid = None
    rows = []

    def flush():
        if cur_targets:
            rows.append({"min_target": min(cur_targets), "orm": int(cur_orm)})

    for r in all_records:
        if r["depth"] == 1:
            flush()
            cur_targets = []
            cur_orm = r["_orm"]
            cur_qid = r["qid"]
        cur_targets.append(r["y_rag"])
        cur_orm = r["_orm"]
    flush()

    with open(sidecar_path, "w", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj) + "\n")

if __name__ == "__main__":
    main()
