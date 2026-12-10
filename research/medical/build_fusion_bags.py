"""Build mixed-outcome training bags from candidate pools and label coverage."""

from answers import strict_option_match

import argparse, gzip, json, os, random, sys
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

def up(x):
    return str(x).upper() if x is not None else ""

def restore_released_bags(path, output):
    """Read the original fold and sampled slot sequence from the published step scores."""
    opener = gzip.open if path.endswith(".gz") else open
    bags = []
    seen = set()
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            qid, fold = row["question_id"], row["fold"]
            ids, outcomes = row["candidate_ids"], row["correct"]
            if (qid in seen or fold not in range(5) or len(ids) != len(outcomes)
                    or set(outcomes) != {0, 1}):
                raise ValueError(f"invalid released training bag for question {qid}")
            seen.add(qid)
            bags.append({"qid": qid, "fold": fold, "trajs": [
                {"traj_idx": tid, "label": outcome} for tid, outcome in zip(ids, outcomes)]})
    if not bags:
        raise ValueError("no training bags in the score file")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w", encoding="utf-8") as dest:
        for bag in bags:
            print(json.dumps(bag), file=dest)
    print(f"Restored {len(bags)} training bags from {path}")


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--bon", help="sample new training bags from a candidate pool")
    source.add_argument("--from-step-scores", help="restore the original bags from the released training JSONL or JSONL.GZ")
    ap.add_argument("--coverage", help="trajectory-level supervision coverage used with --bon")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_questions", type=int, default=1500)
    ap.add_argument("--k", type=int, default=12, help="trajectories per bag")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--heldout_questions_only", action="store_true",
                    help="keep only questions absent from the PRM training coverage; "
                         "use for evaluating held-out questions")
    ap.add_argument("--keep_coverage_trajs", action="store_true",
                    help="disable the default coverage-TRAJECTORY exclusion (not recommended: those "
                         "trajectories fed the heads' training rows)")
    args = ap.parse_args()
    if args.from_step_scores:
        restore_released_bags(args.from_step_scores, args.out)
        return
    if not args.coverage:
        ap.error("--bon requires --coverage")
    rng = random.Random(args.seed)

    cov = set()
    for l in open(args.coverage, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            cov.add((int(r.get("qid", r.get("question_id"))), int(r.get("traj_idx", r.get("traj_index")))))
    cov_qids = {q for q, _ in cov}

    eligible = []
    n_seen = n_unmixed = n_cov_excluded = 0
    with open(args.bon, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = int(rec["question_id"])
            gt = up(rec.get("gt_answer"))
            n_seen += 1
            if args.heldout_questions_only and qid in cov_qids:
                n_cov_excluded += 1
                continue
            trajs = []
            for t in rec.get("trajectories", []):
                if not t.get("steps"):
                    continue
                ti = int(t.get("traj_idx", -1))
                in_cov = (qid, ti) in cov
                if in_cov and not args.keep_coverage_trajs and not args.heldout_questions_only:
                    continue
                lab = 1 if strict_option_match(t.get("extracted_answer"), gt) else 0
                trajs.append((ti, lab, in_cov))
            n_cor = sum(l for _, l, _ in trajs)
            if n_cor == 0 or n_cor == len(trajs):
                n_unmixed += 1
                continue
            eligible.append((qid, gt, trajs))

    rng.shuffle(eligible)
    picked = eligible[: args.n_questions]

    bags, skipped_unmixable = [], 0
    for qid, gt, trajs in picked:
        in_cov = [t for t in trajs if t[2]]
        rest = [t for t in trajs if not t[2]]
        cor = [t for t in rest if t[1] == 1]
        wro = [t for t in rest if t[1] == 0]
        rng.shuffle(cor); rng.shuffle(wro)
        sel = list(in_cov)

        need = lambda lab: max(0, 2 - sum(1 for t in sel if t[1] == lab))
        sel += cor[: need(1)]; cor = cor[need(1):]
        sel += wro[: need(0)]; wro = wro[need(0):]
        pool = cor + wro
        rng.shuffle(pool)
        sel += pool[: max(0, args.k - len(sel))]
        sel = sel[: max(args.k, len(in_cov))]
        if not (any(t[1] == 1 for t in sel) and any(t[1] == 0 for t in sel)):
            skipped_unmixable += 1
            continue
        bags.append((qid, gt, sel))

    order = list(range(len(bags)))
    rng.shuffle(order)
    fold_of = {}
    for pos, i in enumerate(order):
        fold_of[i] = pos % args.folds

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, (qid, gt, sel) in enumerate(bags):
            f.write(json.dumps({
                "qid": qid, "fold": fold_of[i], "gt": gt,
                "trajs": [{"traj_idx": ti, "label": lab, "in_coverage": bool(ic)} for ti, lab, ic in sel],
            }, ensure_ascii=False) + "\n")

    n_traj = sum(len(s) for _, _, s in bags)
    n_covt = sum(1 for _, _, s in bags for t in s if t[2])
    ksz = Counter(len(s) for _, _, s in bags)
    corr_frac = sum(t[1] for _, _, s in bags for t in s) / max(n_traj, 1)
    print(f"fusion bags: {len(bags)} questions ({n_seen} seen, {n_cov_excluded} coverage-questions "
          f"excluded by coverage, {n_unmixed} unmixed-skipped, "
          f"{skipped_unmixable} unmixable-after-fill) -> {args.out}")
    print(f"  trajs={n_traj} (avg {n_traj/max(len(bags),1):.1f}/bag; sizes {dict(sorted(ksz.items()))})")
    print(f"  coverage trajs included={n_covt} | correct-frac={corr_frac:.3f} | folds="
          f"{dict(Counter(fold_of.values()))}")

if __name__ == "__main__":
    main()
