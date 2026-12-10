"""Score candidates using the frozen policy token distributions."""

from device import resolve_device

from answers import strict_option_match

import argparse, json, os, sys, time

from token_prompt import build_prompt
from record_io import partial_path, load_done_qids, append_question, read_partial_records

DEFAULT_VARIANT = "neg_ent_mean"

def load_qids(path):
    with open(path, encoding="utf-8") as f:
        return set(json.load(f)["qids"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "test1273"], required=True)
    ap.add_argument("--bon", required=True)
    ap.add_argument("--spec_dir", default=os.path.join(os.path.dirname(__file__), "splits"))
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_traj_per_q", type=int, default=0, help="0 = all candidates; otherwise limit the pool size")
    ap.add_argument("--max_len", type=int, default=1600)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    try:
        import torch_npu
    except ImportError:
        pass
    args.device = resolve_device(torch, args.device)
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    qids = load_qids(os.path.join(args.spec_dir, f"{args.split}_qids.json"))
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device).eval()

    def _empty_cache():
        try:
            torch.npu.empty_cache()
        except Exception:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    partial = partial_path(args.out)
    done_qids = load_done_qids(partial)
    if done_qids:
        print(f"resume: {len(done_qids)} questions already scored in {os.path.basename(partial)}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pf = open(partial, "a", encoding="utf-8")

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
            prompt = build_prompt(tok, rec.get("full_question", rec["question"]))
            prompt_ids = tok(prompt, return_tensors="pt").input_ids
            p_len = prompt_ids.shape[1]
            trajs = rec.get("trajectories", [])
            if args.max_traj_per_q:
                trajs = trajs[:args.max_traj_per_q]
            q_records = []
            for traj in trajs:
                raw = traj.get("raw", "")
                full_ids = tok(prompt + raw, return_tensors="pt", truncation=True,
                               max_length=args.max_len).input_ids.to(args.device)
                if full_ids.shape[1] <= p_len + 1:
                    continue
                with torch.no_grad():

                    comp = torch.arange(p_len, full_ids.shape[1], device=args.device)
                    pos = comp - 1
                    hidden = model.model(full_ids).last_hidden_state[0, pos]
                    logp = F.log_softmax(model.lm_head(hidden).float(), dim=-1)
                    tok_lp = logp[torch.arange(pos.numel(), device=args.device), full_ids[0, comp]]
                    tok_ent = -(logp.exp() * logp).sum(dim=-1)
                v = {
                    "lp_mean": tok_lp.mean().item(),
                    "lp_min": tok_lp.min().item(),
                    "neg_ent_mean": (-tok_ent.mean()).item(),
                    "neg_ent_max": (-tok_ent.max()).item(),
                }

                strict = strict_option_match(traj.get("extracted_answer"), rec.get("gt_answer"))
                q_records.append({"qid": int(rec["question_id"]), "traj_idx": int(traj.get("traj_idx", -1)),
                                  "is_correct": bool(strict),
                                  "n_steps": int(traj.get("n_steps", 0)),
                                  "score": v[DEFAULT_VARIANT], "variants": v})
            append_question(pf, rec["question_id"], q_records)
            n_scored += 1; n_trajs += len(q_records)
            _empty_cache()
            if n_scored % 25 == 0:
                el = time.time() - t0; rate = n_scored / max(el, 1e-9); done_now = n_done0 + n_scored
                print(f"  {done_now}/{total_q} q (+{n_scored} this run), {n_trajs} trajs | {rate:.2f} q/s "
                      f"elapsed={el/60:.1f}m eta={(total_q - done_now) / max(rate, 1e-9) / 60:.1f}m", flush=True)
    pf.close()

    records = read_partial_records(partial, qids)
    torch.save({"method": "confidence", "split": args.split, "score_variant_default": DEFAULT_VARIANT,
                "records": records}, args.out)
    try:
        os.remove(partial)
    except OSError:
        pass
    print(f"confidence done: {total_q} questions ({len(records)} trajectories) -> {args.out}")
    print(f"  score = {DEFAULT_VARIANT}")

if __name__ == "__main__":
    main()
