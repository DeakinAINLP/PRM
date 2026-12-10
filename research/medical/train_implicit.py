"""Train the outcome-supervised adapter for the Implicit PRM."""

from device import resolve_device

import argparse, json, os, sys, time

from token_prompt import build_prompt

def load_qids(path):
    with open(path, encoding="utf-8") as f:
        return set(json.load(f)["qids"])

def iter_trajs(bon_path, qids, max_per_q):
    """yield (full_question, raw, is_correct, qid, traj_idx) for trajectories whose qid is in `qids`."""
    with open(bon_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["question_id"] not in qids:
                continue
            fq = rec.get("full_question", rec["question"])
            trajs = rec.get("trajectories", [])
            if max_per_q:
                trajs = trajs[:max_per_q]
            for t in trajs:
                yield fq, t.get("raw", ""), bool(t.get("is_correct", False)), \
                    int(rec["question_id"]), int(t.get("traj_idx", -1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bon", required=True)
    ap.add_argument("--spec_dir", default=os.path.join(os.path.dirname(__file__), "splits"))
    ap.add_argument("--split", default="train", help="which spec split's qids to train on")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1600)
    ap.add_argument("--max_traj_per_q", type=int, default=0, help="0 = all candidates; else subsample for cost")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (lower HBM, ~30% slower)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    try:
        import torch_npu
    except ImportError:
        pass
    args.device = resolve_device(torch, args.device)
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(args.seed)
    qids = load_qids(os.path.join(args.spec_dir, f"{args.split}_qids.json"))

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    pad_id = tok.pad_token_id

    print("tokenizing trajectories ...", flush=True)
    prompt_len_cache = {}
    samples = []
    for fq, raw, is_correct, qid, tidx in iter_trajs(args.bon, qids, args.max_traj_per_q):
        if not raw:
            continue
        if qid not in prompt_len_cache:
            p = build_prompt(tok, fq)
            prompt_len_cache[qid] = (p, len(tok(p, add_special_tokens=False).input_ids))
        prompt, p_len = prompt_len_cache[qid]
        ids = tok(prompt + raw, add_special_tokens=False, truncation=True,
                  max_length=args.max_len).input_ids
        if len(ids) <= p_len + 1:
            continue
        samples.append({"ids": ids, "p_len": p_len, "label": 1.0 if is_correct else 0.0})
    n_pos = sum(1 for s in samples if s["label"] > 0.5)
    print(f"  {len(samples)} trajectories ({n_pos} correct / {len(samples)-n_pos} wrong) over "
          f"{len(prompt_len_cache)} questions", flush=True)

    def collate(batch):
        L = max(len(s["ids"]) for s in batch)
        input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        comp = torch.zeros((len(batch), L), dtype=torch.bool)
        labels = torch.zeros(len(batch), dtype=torch.float)
        for i, s in enumerate(batch):
            n = len(s["ids"])
            input_ids[i, :n] = torch.tensor(s["ids"], dtype=torch.long)
            attn[i, :n] = 1
            comp[i, s["p_len"]:n] = True
            labels[i] = s["label"]
        return input_ids, attn, comp, labels

    loader = DataLoader(samples, batch_size=args.batch_size, shuffle=True,
                        drop_last=True, collate_fn=collate)

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
    model.config.use_cache = False
    lora = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    if args.grad_ckpt:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(len(loader) // args.grad_accum, 1)
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)
    print(f"training: {len(samples)} samples -> {total_steps} optimizer steps "
          f"({args.epochs} epoch, batch {args.batch_size}, grad_accum {args.grad_accum})", flush=True)

    def _token_logp(logits, tgt):
        """per-token log-prob of tgt, memory-efficient. Uses fused cross_entropy so the full-vocab
        [B,L,V] float log_softmax is NEVER materialized (that upcast was the NPU-OOM). logits bf16."""
        B, L, V = logits.shape
        return -F.cross_entropy(logits.reshape(B * L, V), tgt.reshape(B * L), reduction="none").reshape(B, L)

    def seq_logratio(input_ids, attn, comp):
        """r = β Σ_{completion tokens} [logp_θ(tok) − logp_ref(tok)]  -> [B]. position i predicts token i+1."""
        tgt = input_ids[:, 1:]
        cmask = comp[:, 1:].float()
        lp_t = _token_logp(model(input_ids=input_ids, attention_mask=attn).logits[:, :-1, :], tgt)
        with torch.no_grad(), model.disable_adapter():
            lp_r = _token_logp(model(input_ids=input_ids, attention_mask=attn).logits[:, :-1, :], tgt)
        return args.beta * ((lp_t - lp_r) * cmask).sum(dim=1)

    model.train()
    gstep = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        run_loss, run_acc, n = 0.0, 0.0, 0
        opt.zero_grad()
        for i, (input_ids, attn, comp, labels) in enumerate(loader):
            input_ids, attn, comp, labels = (input_ids.to(args.device), attn.to(args.device),
                                             comp.to(args.device), labels.to(args.device))
            r = seq_logratio(input_ids, attn, comp)
            loss = F.binary_cross_entropy_with_logits(r, labels)
            (loss / args.grad_accum).backward()
            with torch.no_grad():
                run_loss += loss.item()
                run_acc += ((r > 0).float() == labels).float().mean().item()
                n += 1
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sched.step(); opt.zero_grad(); gstep += 1
                if gstep % 10 == 0:
                    el = time.time() - t0
                    rate = gstep / max(el, 1e-9)
                    eta = (total_steps - gstep) / max(rate, 1e-9)
                    print(f"  step {gstep}/{total_steps} loss={run_loss/n:.4f} acc={run_acc/n:.3f} "
                          f"| {rate:.2f}it/s elapsed={el/60:.1f}m eta={eta/60:.1f}m lr={sched.get_last_lr()[0]:.2e}",
                          flush=True)
        print(f"epoch {epoch+1}/{args.epochs}: loss={run_loss/max(n,1):.4f} acc={run_acc/max(n,1):.3f}",
              flush=True)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    with open(os.path.join(args.out, "implicit_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"method": "implicit", "beta": args.beta, "lora_rank": args.lora_rank,
                   "n_train_trajs": len(samples), "epochs": args.epochs, "base": args.model}, f)
    print(f"implicit LoRA saved -> {args.out}  (beta={args.beta}). Score with score_implicit.py.")

if __name__ == "__main__":
    main()
