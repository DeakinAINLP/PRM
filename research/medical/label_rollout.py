"""Estimate reachability with sampled completions from each reasoning prefix."""

import argparse, json, os, sys, time
from pathlib import Path

from trajectory import STEP_PATTERN, parse_trajectory, build_cumulative_prefix, extract_answer
from answers import exact_match

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

def load_coverage(path):
    cov = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            qid = r.get("qid", r.get("question_id"))
            ti = r.get("traj_idx", r.get("traj_index"))
            if qid is None or ti is None:
                raise ValueError(f"coverage row missing qid/traj_idx: {list(r.keys())}")
            cov.add((int(qid), int(ti)))
    return cov

def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done.add((int(r["qid"]), int(r["traj_idx"])))
                except Exception:
                    continue
    return done

def raw_prefix_through(raw, steps, step_idx):
    """GENERATION context prefix: the raw assistant text up to (and including) step `step_idx` (0-based),
    sliced at the real "Step N:" boundary so the continuation is byte-faithful to the policy's own output.
    Falls back to build_cumulative_prefix reconstruction when the marker count != step count."""
    matches = list(STEP_PATTERN.finditer(raw or ""))
    if len(matches) == len(steps) and step_idx + 1 < len(matches):
        return raw[:matches[step_idx + 1].start()].rstrip()
    return build_cumulative_prefix(steps, step_idx + 1)

def build_traj_contexts(fmt_prompt, fq, steps, raw):
    """-> (gen_contexts, depths) for the INTERNAL steps 0..n-2 of one trajectory (terminal handled separately)."""
    ctxs, depths = [], []
    for si in range(len(steps) - 1):
        ctxs.append(fmt_prompt(fq) + raw_prefix_through(raw, steps, si))
        depths.append(si)
    return ctxs, depths

def label_rows_for_traj(qid, ti, fq, steps, per_step_fracs, terminal_target):
    """assemble reachability-schema rows: internal steps get MC fractions, terminal gets the 0/1 outcome."""
    rows = []
    for si in range(len(steps)):
        prefix_full = "\n".join(str(s) for s in steps[:si + 1])
        target = terminal_target if si == len(steps) - 1 else per_step_fracs[si]
        rows.append({"qid": int(qid), "traj_idx": int(ti), "depth": si + 1,
                     "full_question": fq, "prefix_full": prefix_full, "target": float(target)})
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bon", required=True, help="train BoN jsonl (label source)")
    ap.add_argument("--coverage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--K", type=int, default=8, help="rollouts per internal step (MC hard-estimation)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--max_model_len", type=int, default=2048)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--batch_questions", type=int, default=64, help="questions per vLLM generate() call")
    ap.add_argument("--limit", type=int, default=0, help="only the first N covered trajectories (smoke)")
    args = ap.parse_args()

    cov = load_coverage(args.coverage)
    done = load_done(args.out)
    from generate import VLLMBackend
    backend = VLLMBackend(args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                          gpu_memory_utilization=args.gpu_memory_utilization)
    SP = backend.SamplingParams
    sp = SP(n=args.K, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    from record_io import repair_trailing_newline
    repair_trailing_newline(args.out)
    out_f = open(args.out, "a", encoding="utf-8")
    n_traj = n_rows = 0
    t0 = time.time()
    stop = False

    def flush_batch(batch):
        """batch = list of dicts {qid,ti,fq,steps,raw,gt,options,term_target}. Generate all internal-step
        rollouts in ONE llm.generate call, regroup, write per-trajectory rows."""
        nonlocal n_traj, n_rows
        contexts, owner = [], []
        for bi, b in enumerate(batch):
            ctxs, depths = build_traj_contexts(backend.format_prompt, b["fq"], b["steps"], b["raw"])
            for c, d in zip(ctxs, depths):
                contexts.append(c); owner.append((bi, d))
        fracs = {bi: {} for bi in range(len(batch))}
        if contexts:
            outs = backend.llm.generate(contexts, sp, use_tqdm=False)
            for (bi, d), out in zip(owner, outs):
                b = batch[bi]
                reached = sum(1 for o in out.outputs
                              if exact_match(extract_answer(o.text), b["gt"], options=b["options"]))
                fracs[bi][d] = reached / max(args.K, 1)
        for bi, b in enumerate(batch):
            per_step = [fracs[bi].get(si, 0.0) for si in range(len(b["steps"]) - 1)]
            rows = label_rows_for_traj(b["qid"], b["ti"], b["fq"], b["steps"], per_step, b["term_target"])
            for r in rows:
                out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_traj += 1; n_rows += len(rows)
        out_f.flush()
        el = time.time() - t0
        print(f"  {n_traj} trajs, {n_rows} rows | {n_traj/max(el,1e-9):.2f} traj/s elapsed={el/60:.1f}m", flush=True)

    batch = []
    with open(args.bon, encoding="utf-8") as f:
        for line in f:
            if stop or not line.strip():
                continue
            rec = json.loads(line)
            qid = int(rec["question_id"])
            fq = rec.get("full_question", rec["question"])
            options = rec.get("options", [])
            gt = rec.get("gt_answer", "")
            for t in rec.get("trajectories", []):
                ti = int(t.get("traj_idx", -1))
                if (qid, ti) not in cov or (qid, ti) in done:
                    continue
                steps = [str(s) for s in t.get("steps", [])]
                if not steps:
                    continue
                term = 1.0 if exact_match(t.get("extracted_answer"), gt, options=options) else 0.0
                batch.append({"qid": qid, "ti": ti, "fq": fq, "steps": steps, "raw": t.get("raw", ""),
                              "gt": gt, "options": options, "term_target": term})
                if args.limit and (n_traj + len(batch)) >= args.limit:
                    flush_batch(batch); batch = []; stop = True; break
            if len(batch) >= args.batch_questions:
                flush_batch(batch); batch = []
    if batch and not stop:
        flush_batch(batch)
    out_f.close()
    if not (args.limit or stop):
        Path(args.out + ".done").write_text(f"{n_traj} trajs, {n_rows} rows\n", encoding="utf-8")
    print(f"rollout labels done: {n_traj} trajs, {n_rows} rows -> {args.out}", flush=True)

if __name__ == "__main__":
    main()
