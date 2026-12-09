"""Generate step critiques and score their verdict tokens."""

from device import resolve_device

from answers import strict_option_match

import argparse, json, os, sys

from formats import build_vmc_prompt
from record_io import partial_path, load_done_qids, append_question, read_partial_records, repair_trailing_newline

PROMPT_SUFFIX = "\n\nCritique:"
VERDICT_SCAFFOLD = "\nVerdict:"

def load_qids(path):
    with open(path, encoding="utf-8") as f:
        return set(json.load(f)["qids"])

def _agg_min(steps):
    return float(min(steps)) if steps else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "test1273"], required=True)
    ap.add_argument("--bon", required=True)
    ap.add_argument("--adapter", default=None, help="gen_sft LoRA dir; OMIT for the zero-shot ablation")
    ap.add_argument("--spec_dir", default=os.path.join(os.path.dirname(__file__), "splits"))
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--method_name", default="generative")
    ap.add_argument("--batch_size", type=int, default=8)

    ap.add_argument("--max_len", type=int, default=1280)
    ap.add_argument("--max_new_tokens", type=int, default=48, help="critique generation length cap")
    ap.add_argument("--direct", action="store_true", help="ablation: skip CoT, read P(Yes) right after the prompt")
    ap.add_argument("--max_traj_per_q", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    try:
        import torch_npu
    except ImportError:
        pass
    args.device = resolve_device(torch, args.device)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    qids = load_qids(os.path.join(args.spec_dir, f"{args.split}_qids.json"))
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    tok.padding_side = "left"
    tok.truncation_side = "left"

    pad_id = tok.pad_token_id

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
    base.config.use_cache = True
    model = (PeftModel.from_pretrained(base, args.adapter).to(args.device) if args.adapter else base).eval()

    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner, lm_head = causal.model, causal.lm_head

    yes_id = tok(" Yes", add_special_tokens=False).input_ids[0]
    no_id = tok(" No", add_special_tokens=False).input_ids[0]
    print(f"verdict tokens: ' Yes'->{yes_id}  ' No'->{no_id}  | adapter={args.adapter or 'NONE (zero-shot)'} "
          f"| direct={args.direct}", flush=True)

    def _empty_cache():
        try:
            torch.npu.empty_cache()
        except Exception:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    @torch.no_grad()
    def gen_critiques(prompts):
        """greedily generate a critique per prompt; return the first line (the critique), truncated."""
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len, add_special_tokens=True)
        ids = enc.input_ids.to(args.device); attn = enc.attention_mask.to(args.device)
        out = model.generate(input_ids=ids, attention_mask=attn, max_new_tokens=args.max_new_tokens,
                             do_sample=False, pad_token_id=pad_id)
        gen = out[:, ids.shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        return [t.split("\n")[0].strip()[:300] for t in texts]

    @torch.no_grad()
    def p_yes(read_prompts):
        """P(Yes) = softmax over {' Yes',' No'} at the token right after '...Verdict:'.
        Inner-model forward + lm_head at the LAST position only (left-pad -> [-1] is the real last
        token) — never materializes the full [B,L,V] logits (the 4GB/batch fragmentation OOM)."""
        enc = tok(read_prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len, add_special_tokens=True)
        ids = enc.input_ids.to(args.device); attn = enc.attention_mask.to(args.device)
        h = inner(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state[:, -1, :]
        logits = lm_head(h)
        two = torch.stack([logits[:, yes_id], logits[:, no_id]], dim=-1)
        return torch.softmax(two.float(), dim=-1)[:, 0].cpu().tolist()

    def score_step_prompts(step_prompts):
        """step_prompts = [build_vmc_prompt(..)+PROMPT_SUFFIX]; -> P(Yes) per step (batched)."""
        scores = []
        for b in range(0, len(step_prompts), args.batch_size):
            chunk = step_prompts[b:b + args.batch_size]
            if args.direct:
                reads = [sp + VERDICT_SCAFFOLD for sp in chunk]
            else:
                crits = gen_critiques(chunk)
                reads = [f"{sp} {c}{VERDICT_SCAFFOLD}" for sp, c in zip(chunk, crits)]
            scores.extend(p_yes(reads))
        return scores

    partial = partial_path(args.out)
    repair_trailing_newline(partial)
    done_qids = load_done_qids(partial)
    if done_qids:
        print(f"resume: {len(done_qids)} questions already scored in {os.path.basename(partial)}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pf = open(partial, "a", encoding="utf-8")

    import time
    n_scored, n_trajs, total_q, n_done0, t0 = 0, 0, len(qids), len(done_qids), time.time()
    with open(args.bon, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["question_id"] not in qids:
                continue
            if int(rec["question_id"]) in done_qids:
                continue
            fq = rec.get("full_question", rec["question"])
            gt = str(rec.get("gt_answer", "")).upper()
            trajs = rec.get("trajectories", [])
            if args.max_traj_per_q:
                trajs = trajs[:args.max_traj_per_q]

            items = []
            for t in trajs:
                steps = t.get("steps", [])
                if not steps:
                    continue
                strict = (strict_option_match(t.get("extracted_answer"), gt))
                for si in range(len(steps)):
                    prefix = "\n".join(str(s) for s in steps[:si + 1])
                    items.append((int(t.get("traj_idx", -1)), si, bool(strict),
                                  build_vmc_prompt(fq, prefix) + PROMPT_SUFFIX))
            if not items:
                append_question(pf, rec["question_id"], [])
                done_qids.add(int(rec["question_id"])); continue
            scores = score_step_prompts([it[3] for it in items])
            by_traj = {}
            for (ti, si, isc, _), sc in zip(items, scores):
                d = by_traj.setdefault(ti, {"steps": {}, "is_correct": isc})
                d["steps"][si] = float(sc)
            q_records = []
            for ti, d in by_traj.items():
                step_scores = [d["steps"][si] for si in sorted(d["steps"])]
                q_records.append({"qid": int(rec["question_id"]), "traj_idx": int(ti),
                                  "is_correct": bool(d["is_correct"]), "n_steps": len(step_scores),
                                  "score": _agg_min(step_scores), "step_scores": step_scores})
            append_question(pf, rec["question_id"], q_records)
            n_scored += 1; n_trajs += len(q_records)
            _empty_cache()
            if n_scored % 10 == 0:
                el = time.time() - t0; rate = n_scored / max(el, 1e-9); done_now = n_done0 + n_scored
                print(f"  {done_now}/{total_q} q (+{n_scored} this run), {n_trajs} trajs | {rate:.3f} q/s "
                      f"elapsed={el/60:.1f}m eta={(total_q - done_now) / max(rate, 1e-9) / 60:.1f}m", flush=True)
    pf.close()

    records = read_partial_records(partial)
    torch.save({"method": args.method_name, "split": args.split, "aggregation_default": "min",
                "records": records}, args.out)
    try:
        os.remove(partial)
    except OSError:
        pass
    n_cov = len({r["qid"] for r in records})
    print(f"{args.method_name} done: {n_cov}/{total_q} questions covered ({len(records)} trajectories) -> {args.out}")
    if n_cov < total_q:
        print(f"  [WARN] {total_q - n_cov} question(s) missing from the cache -> re-run to resume", flush=True)
    print("  score = min(P(Yes) per step); outcomes use strict option-letter matching")

if __name__ == "__main__":
    main()
