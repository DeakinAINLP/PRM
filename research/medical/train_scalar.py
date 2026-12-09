"""Fit a LoRA adapter and scalar reward head to step-level targets."""

from device import resolve_device

import argparse, json, os, sys, time

from formats import build_vmc_prompt

def load_rows(path, head_type, restrict=None):
    """yield (input_text, target_float) per step-row. If `restrict` is a set of qids, keep only
    rows whose qid is in it."""
    n_bad = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                n_bad += 1
                continue
            if restrict is not None:
                q = r.get("qid", r.get("question_id"))
                if q is None or int(q) not in restrict:
                    continue
            if head_type == "correctness":
                txt = r.get("input_with_evi")
                tgt = r.get("y_rag")
            else:
                txt = build_vmc_prompt(r["full_question"], r.get("prefix_full", ""))
                tgt = r.get("target")
            if txt is None or tgt is None:
                continue
            yield txt, float(tgt)
    if n_bad:
        print(f"[load_rows] skipped {n_bad} unparseable line(s) in {path}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head_type", choices=["correctness", "reachability"], required=True)
    ap.add_argument("--labels_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1280)
    ap.add_argument("--max_rows", type=int, default=0, help="0 = all; else subsample rows for a faster first pass")
    ap.add_argument("--restrict_qids", default=None,
                    help="JSON object with a qids array restricting the training set")
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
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
    from scalar_head import MLPHead

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    tok.padding_side = "right"
    pad_id = tok.pad_token_id

    print(f"tokenizing {args.head_type} rows ...", flush=True)
    import random as _rnd
    restrict = None
    if args.restrict_qids:
        with open(args.restrict_qids, encoding="utf-8") as f:
            restrict = set(int(q) for q in json.load(f)["qids"])
        print(f"restrict_qids: keeping only {len(restrict)} qids from {args.restrict_qids}", flush=True)
    rows = list(load_rows(args.labels_file, args.head_type, restrict))
    if args.max_rows and len(rows) > args.max_rows:
        rows = _rnd.Random(args.seed).sample(rows, args.max_rows)
    samples = []
    for txt, tgt in rows:
        ids = tok(txt, add_special_tokens=False, truncation=True, max_length=args.max_len).input_ids
        if len(ids) < 1:
            continue
        samples.append((ids, tgt))
    print(f"  {len(samples)} step-rows (of {len(rows)} loaded)", flush=True)

    def collate(batch):
        L = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        tgts = torch.zeros(len(batch), dtype=torch.float)
        for i, (ids, t) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attn[i, :len(ids)] = 1
            tgts[i] = t
        return input_ids, attn, tgts

    loader = DataLoader(samples, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate)

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
    base.config.use_cache = False
    lora = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(base, lora)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    hidden_dim = model.config.hidden_size
    mlp = MLPHead(hidden_dim, 256, use_sigmoid=True).to(args.device).to(torch.bfloat16)

    encoder = model.base_model.model.model
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad] + list(mlp.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(len(loader) // args.grad_accum, 1)
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio * total_steps), total_steps)
    print(f"training: {len(samples)} rows -> {total_steps} optimizer steps "
          f"({args.epochs} epoch, batch {args.batch_size}, grad_accum {args.grad_accum})", flush=True)

    def score(input_ids, attn):
        h = encoder(input_ids=input_ids, attention_mask=attn).last_hidden_state
        last = attn.sum(dim=1) - 1
        pooled = h[torch.arange(h.size(0), device=h.device), last]
        return mlp(pooled).squeeze(-1).float()

    model.train(); mlp.train()
    gstep, t0 = 0, time.time()
    for epoch in range(args.epochs):
        run_loss, n = 0.0, 0
        opt.zero_grad()
        for i, (input_ids, attn, tgts) in enumerate(loader):
            input_ids, attn, tgts = input_ids.to(args.device), attn.to(args.device), tgts.to(args.device)
            pred = score(input_ids, attn).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(pred, tgts)
            (loss / args.grad_accum).backward()
            run_loss += loss.item(); n += 1
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sched.step(); opt.zero_grad(); gstep += 1
                if gstep % 10 == 0:
                    el = time.time() - t0; rate = gstep / max(el, 1e-9)
                    print(f"  step {gstep}/{total_steps} loss={run_loss/n:.4f} "
                          f"| {rate:.2f}it/s elapsed={el/60:.1f}m eta={(total_steps-gstep)/max(rate,1e-9)/60:.1f}m "
                          f"lr={sched.get_last_lr()[0]:.2e}", flush=True)
        print(f"epoch {epoch+1}/{args.epochs}: loss={run_loss/max(n,1):.4f}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    torch.save(mlp.state_dict(), os.path.join(args.out, "mlp_head.pt"))
    with open(os.path.join(args.out, "judge_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"head_type": args.head_type, "hidden_dim": hidden_dim, "n_rows": len(samples),
                   "epochs": args.epochs, "base": args.model, "use_sigmoid": True}, f)
    print(f"{args.head_type} head saved -> {args.out} (LoRA + mlp_head.pt). Score with score_scalar.py.")

if __name__ == "__main__":
    main()
