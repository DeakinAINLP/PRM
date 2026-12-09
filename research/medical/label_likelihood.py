"""Measure changes in the gold option log-likelihood margin for supervised training."""

from device import resolve_device

import argparse, json, os, sys, time

from formats import build_vmc_prompt

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def load_coverage(path):
    """-> set of (qid, traj_idx) to label; None if no coverage given (label all)."""
    if not path:
        return None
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

def gt_index(gt_answer, options):
    """Map the gold letter (or text) to an option index; -1 if unresolved."""
    g = str(gt_answer).strip()
    if len(g) == 1 and g.upper() in LETTERS:
        idx = LETTERS.index(g.upper())
        return idx if idx < len(options) else -1
    for i, o in enumerate(options):
        if str(o).strip() == g:
            return i
    return -1

def load_done(out_path):
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bon", required=True, help="training BoN jsonl")
    ap.add_argument("--coverage", default=None, help="restrict to these (qid,traj_idx); shares the judge coverage")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_len", type=int, default=1536, help="context cap (p99 prefix ~630 tok); LEFT-truncated")
    ap.add_argument("--scale", type=float, default=5.0, help="target = sigmoid(MCNIG/scale)")
    ap.add_argument("--clip", type=float, default=20.0, help="clip |NetInfo_i - NetInfo_0| before squashing")
    ap.add_argument("--max_traj_per_q", type=int, default=0)
    args = ap.parse_args()

    import math
    import torch
    try:
        import torch_npu
    except ImportError:
        pass
    args.device = resolve_device(torch, args.device)
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    tok.padding_side = "right"
    tok.truncation_side = "left"

    pad_id = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
    model.config.use_cache = False
    model.eval()

    def _empty_cache():
        try:
            torch.npu.empty_cache()
        except Exception:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    @torch.no_grad()
    def option_logprobs(context, options):
        """-> list[float] I_i(opt) = sum_t log P(opt_text_t | context) for each option.
        Batches the options; token log-probs via fused cross_entropy (NO [B,L,V] float)."""
        ctx_ids = tok(context, add_special_tokens=True, truncation=True, max_length=args.max_len).input_ids
        seqs, opt_spans = [], []
        for opt in options:
            opt_ids = tok(" " + str(opt).strip(), add_special_tokens=False).input_ids
            if not opt_ids:
                opt_ids = tok(str(opt).strip() or ".", add_special_tokens=False).input_ids
            full = ctx_ids + opt_ids
            seqs.append(full)
            opt_spans.append((len(ctx_ids), len(full)))
        L = max(len(s) for s in seqs)
        B = len(seqs)
        input_ids = torch.full((B, L), pad_id, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        for b, s in enumerate(seqs):
            input_ids[b, :len(s)] = torch.tensor(s, dtype=torch.long)
            attn[b, :len(s)] = 1
        input_ids = input_ids.to(args.device); attn = attn.to(args.device)

        hidden = model.model(input_ids=input_ids, attention_mask=attn).last_hidden_state
        out = []
        for b, (st, en) in enumerate(opt_spans):
            h = hidden[b, max(st - 1, 0):en - 1, :]
            lg = model.lm_head(h)
            tgt = input_ids[b, st:en]
            out.append(float(-F.cross_entropy(lg, tgt, reduction="sum").item()))
        return out

    cov = load_coverage(args.coverage)
    done = load_done(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fout = open(args.out, "a", encoding="utf-8")

    n_traj, n_rows, n_skip_gt, t0 = 0, 0, 0, time.time()
    base_cache = {}
    with open(args.bon, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = int(rec["question_id"])
            fq = rec.get("full_question", rec["question"])
            options = list(rec.get("options", []))
            gi = gt_index(rec.get("gt_answer", ""), options)
            if gi < 0 or len(options) < 2:
                n_skip_gt += 1
                continue

            def netinfo(prefix):
                ctx = build_vmc_prompt(fq, prefix)
                lps = option_logprobs(ctx, options)
                wrong = [lps[j] for j in range(len(options)) if j != gi]
                return lps[gi] - (max(wrong) if wrong else 0.0)

            if qid not in base_cache:
                base_cache[qid] = netinfo("")
            ni0 = base_cache[qid]

            trajs = rec.get("trajectories", [])
            if args.max_traj_per_q:
                trajs = trajs[:args.max_traj_per_q]
            for t in trajs:
                ti = int(t.get("traj_idx", -1))
                if cov is not None and (qid, ti) not in cov:
                    continue
                if (qid, ti) in done:
                    continue
                steps = t.get("steps", [])
                if not steps:
                    continue
                n_traj += 1
                for si in range(len(steps)):
                    prefix = "\n".join(steps[: si + 1])
                    ni = netinfo(prefix)
                    mcnig = max(min(ni - ni0, args.clip), -args.clip)
                    target = 1.0 / (1.0 + math.exp(-mcnig / args.scale))
                    fout.write(json.dumps({
                        "qid": qid, "traj_idx": ti, "depth": si + 1,
                        "full_question": fq, "prefix_full": prefix,
                        "target": float(target),
                    }, ensure_ascii=False) + "\n")
                    n_rows += 1
                if n_traj % 50 == 0:
                    fout.flush()
                    _empty_cache()
                    el = time.time() - t0
                    print(f"  {n_traj} trajs, {n_rows} steps | {n_traj/max(el,1e-9):.2f} traj/s "
                          f"elapsed={el/60:.1f}m", flush=True)
    fout.close()
    print(f"MCNIG labels done: {n_traj} trajs, {n_rows} steps -> {args.out} "
          f"(skipped {n_skip_gt} questions: no resolvable GT/options)")

if __name__ == "__main__":
    main()
