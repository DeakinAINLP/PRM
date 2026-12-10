"""Apply a scalar reward head to each step and aggregate the trajectory scores."""

from device import resolve_device

from answers import strict_option_match

import argparse, json, os, sys, time

from formats import build_vmc_prompt
from formats import format_input_with_evidence
from record_io import partial_path, load_done_qids, append_question, read_partial_records

def load_qids(path):
    with open(path, encoding="utf-8") as f:
        return set(json.load(f)["qids"])

def _agg(steps, how):
    """Trajectory score from the native head aggregation."""
    if not steps:
        return 0.0
    if how == "mean":
        return float(sum(steps) / len(steps))
    if how == "last":
        return float(steps[-1])
    if how == "skip_last_mean":
        return float(sum(steps[:-1]) / max(len(steps) - 1, 1)) if len(steps) > 1 else float(steps[0])
    if how == "product":
        p = 1.0
        for s in steps:
            p *= max(min(float(s), 1.0), 1e-6)
        return float(p)
    return float(min(steps))

def resolve_default_agg(head_type, override, method_name=None):
    if override:
        return override
    named = {"likelihood": "product", "medprm": "min"}
    return named.get((method_name or "").lower(), "skip_last_mean" if head_type == "correctness" else "min")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head_type", choices=["correctness", "reachability"], required=True)
    ap.add_argument("--split", choices=["dev300", "test1273"], required=True)
    ap.add_argument("--bon", required=True)
    ap.add_argument("--adapter", required=True, help="head dir with LoRA adapter + mlp_head.pt")
    ap.add_argument("--spec_dir", default=os.path.join(os.path.dirname(__file__), "splits"))
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--top_k", type=int, default=5, help="evidence docs for correctness")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1280)
    ap.add_argument("--max_traj_per_q", type=int, default=0)
    ap.add_argument("--method_name", default=None,
                    help="cache 'method' label; defaults to head_type. Use 'MedPRM'/'Likelihood' "
                         "when a method reuses the correctness/reachability prompt+head architecture.")
    ap.add_argument("--default_agg", choices=["min", "mean", "last", "skip_last_mean", "product"], default=None,
                    help="convenience score-field aggregation; defaults per head_type "
                         "(analyze sweeps all aggs from step_scores regardless).")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    method_name = args.method_name or args.head_type
    dagg = resolve_default_agg(args.head_type, args.default_agg, method_name)

    import torch
    try:
        import torch_npu
    except ImportError:
        pass
    args.device = resolve_device(torch, args.device)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from scalar_head import MLPHead

    qids = load_qids(os.path.join(args.spec_dir, f"{args.split}_qids.json"))
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    tok.padding_side = "right"

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.adapter).to(args.device).eval()
    encoder = model.base_model.model.model
    hidden_dim = model.config.hidden_size
    mlp = MLPHead(hidden_dim, 256, use_sigmoid=True).to(args.device).to(torch.bfloat16)
    sd = torch.load(os.path.join(args.adapter, "mlp_head.pt"), map_location=args.device, weights_only=True)
    mlp.load_state_dict(sd)
    mlp.eval()

    @torch.no_grad()
    def score_texts(texts):
        """-> list[float] sigmoid score per text (last-token hidden -> MLP)."""
        enc = tok(texts, add_special_tokens=False, return_tensors="pt", truncation=True,
                  max_length=args.max_len, padding=True)
        ids = enc.input_ids.to(args.device); attn = enc.attention_mask.to(args.device)
        h = encoder(input_ids=ids, attention_mask=attn).last_hidden_state
        last = attn.sum(dim=1) - 1
        pooled = h[torch.arange(h.size(0), device=h.device), last]
        return mlp(pooled).squeeze(-1).float().cpu().tolist()

    def build_text(head_type, full_q, prefix, evidence):
        if head_type == "correctness":
            return format_input_with_evidence(full_q, prefix, evidence[:args.top_k])
        return build_vmc_prompt(full_q, prefix)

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
            fq = rec.get("full_question", rec["question"])
            gt = str(rec.get("gt_answer", "")).upper()
            evidence = list(rec.get("related_docs", []))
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
                    prefix = "\n".join(steps[:si + 1])
                    items.append((int(t.get("traj_idx", -1)), si, bool(strict),
                                  build_text(args.head_type, fq, prefix, evidence)))
            by_traj = {}
            for b in range(0, len(items), args.batch_size):
                chunk = items[b:b + args.batch_size]
                scores = score_texts([c[3] for c in chunk])
                for (ti, si, isc, _), sc in zip(chunk, scores):
                    d = by_traj.setdefault(ti, {"steps": {}, "is_correct": isc})
                    d["steps"][si] = float(sc)
            q_records = []
            for ti, d in by_traj.items():
                step_scores = [d["steps"][si] for si in sorted(d["steps"])]
                q_records.append({"qid": int(rec["question_id"]), "traj_idx": int(ti),
                                  "is_correct": bool(d["is_correct"]), "n_steps": len(step_scores),
                                  "score": _agg(step_scores, dagg),
                                  "step_scores": step_scores})
            append_question(pf, rec["question_id"], q_records)
            n_scored += 1; n_trajs += len(q_records)
            _empty_cache()
            if n_scored % 25 == 0:
                el = time.time() - t0; rate = n_scored / max(el, 1e-9); done_now = n_done0 + n_scored
                print(f"  {done_now}/{total_q} q (+{n_scored} this run), {n_trajs} trajs | {rate:.2f} q/s "
                      f"elapsed={el/60:.1f}m eta={(total_q - done_now) / max(rate, 1e-9) / 60:.1f}m", flush=True)
    pf.close()

    records = read_partial_records(partial, qids)
    torch.save({"method": method_name, "split": args.split, "aggregation_default": dagg,
                "records": records}, args.out)
    try:
        os.remove(partial)
    except OSError:
        pass
    print(f"{method_name} done: {total_q} questions ({len(records)} trajectories) -> {args.out}")
    print(f"  score = {dagg}(step_scores); outcomes use strict option-letter matching")

if __name__ == "__main__":
    main()
