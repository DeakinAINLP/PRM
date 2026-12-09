"""Train a critique-and-verdict adapter on labeled reasoning steps."""

from device import resolve_device

import argparse, json, os, sys, time

from formats import build_vmc_prompt

PROMPT_SUFFIX = "\n\nCritique:"
VERDICT_SCAFFOLD = "\nVerdict:"

def load_rows(path, restrict=None):
    """yield (prompt_text, completion_text) per step-row. restrict = optional set of qids (optional question mask)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if restrict is not None:
                q = r.get("qid", r.get("question_id"))
                if q is None or int(q) not in restrict:
                    continue
            fq, pf = r.get("full_question"), r.get("prefix_full")
            crit, verd = r.get("critique"), r.get("verdict")
            if fq is None or pf is None or verd is None:
                continue
            crit = (crit or "").strip()
            prompt = build_vmc_prompt(fq, pf) + PROMPT_SUFFIX
            completion = f" {crit}{VERDICT_SCAFFOLD} {verd}"
            yield prompt, completion

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1280)
    ap.add_argument("--max_rows", type=int, default=16000, help="0=all; else representative subsample (fair budget)")
    ap.add_argument("--restrict_qids", default=None, help="JSON {'qids':[...]} to specify training question IDs")
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    try:
        import torch_npu
    except ImportError:
        pass
    args.device = resolve_device(torch, args.device)
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
    from peft import LoraConfig, get_peft_model
    import random as _rnd

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    tok.padding_side = "right"
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id

    restrict = None
    if args.restrict_qids:
        with open(args.restrict_qids, encoding="utf-8") as f:
            restrict = set(int(q) for q in json.load(f)["qids"])
        print(f"restrict_qids: keeping only {len(restrict)} qids", flush=True)

    print("tokenizing generative SFT rows ...", flush=True)
    rows = list(load_rows(args.labels_file, restrict))
    if args.max_rows and len(rows) > args.max_rows:
        rows = _rnd.Random(args.seed).sample(rows, args.max_rows)

    samples = []
    for prompt, completion in rows:
        p_ids = tok(prompt, add_special_tokens=True).input_ids
        c_ids = tok(completion, add_special_tokens=False).input_ids + [eos_id]
        if len(p_ids) + len(c_ids) > args.max_len:
            keep = args.max_len - len(c_ids)
            if keep < 8:
                continue
            p_ids = p_ids[-keep:]
        input_ids = p_ids + c_ids
        labels = [-100] * len(p_ids) + c_ids
        samples.append((input_ids, labels))
    print(f"  {len(samples)} SFT rows (of {len(rows)} loaded)", flush=True)

    def collate(batch):
        L = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (ids, lab) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            labels[i, :len(lab)] = torch.tensor(lab, dtype=torch.long)
            attn[i, :len(ids)] = 1
        return input_ids, attn, labels

    loader = DataLoader(samples, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate)

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
    base.config.use_cache = False
    lora = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(base, lora)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(len(loader) // args.grad_accum, 1)
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio * total_steps), total_steps)
    print(f"SFT: {len(samples)} rows -> {total_steps} optimizer steps "
          f"({args.epochs} epoch, batch {args.batch_size}, grad_accum {args.grad_accum})", flush=True)

    model.train()
    gstep, t0 = 0, time.time()
    for epoch in range(args.epochs):
        run_loss, n = 0.0, 0
        opt.zero_grad()
        for i, (input_ids, attn, labels) in enumerate(loader):
            input_ids, attn, labels = input_ids.to(args.device), attn.to(args.device), labels.to(args.device)
            loss = model(input_ids=input_ids, attention_mask=attn, labels=labels).loss
            (loss / args.grad_accum).backward()
            run_loss += loss.item(); n += 1
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sched.step(); opt.zero_grad(); gstep += 1
                if gstep % 10 == 0:
                    el = time.time() - t0; rate = gstep / max(el, 1e-9)
                    print(f"  step {gstep}/{total_steps} loss={run_loss/n:.4f} | {rate:.2f}it/s "
                          f"elapsed={el/60:.1f}m eta={(total_steps-gstep)/max(rate,1e-9)/60:.1f}m "
                          f"lr={sched.get_last_lr()[0]:.2e}", flush=True)
        print(f"epoch {epoch+1}/{args.epochs}: loss={run_loss/max(n,1):.4f}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    with open(os.path.join(args.out, "gen_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"head_type": "generative", "n_rows": len(samples), "epochs": args.epochs,
                   "base": args.model, "prompt_suffix": PROMPT_SUFFIX, "verdict_scaffold": VERDICT_SCAFFOLD}, f)
    print(f"generative SFT adapter saved -> {args.out}. Score with score_generative.py --adapter {args.out}.")

if __name__ == "__main__":
    main()
