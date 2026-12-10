"""Score generated steps using the adapter-to-policy log probability ratio."""

from device import resolve_device

from answers import strict_option_match

import argparse, json, os, re, sys, time

from token_prompt import build_prompt
from record_io import partial_path, load_done_qids, append_question, read_partial_records

STEP_RE = re.compile(r"Step\s*\d+\s*:")
DEFAULT_AGG = "min"

def load_qids(path):
    with open(path, encoding="utf-8") as f:
        return set(json.load(f)["qids"])

def segment_step_sums(raw, comp_char_starts, comp_values):
    """Sum per-token `comp_values` into steps delimited by 'Step k:' markers in `raw`.

    comp_char_starts[i] = char offset (into `raw`) where completion token i starts.
    Returns a list of per-step sums (length = #markers; whole-completion as 1 step if none)."""
    marks = [m.start() for m in STEP_RE.finditer(raw)]
    if not marks:
        return [float(sum(comp_values))] if comp_values else [0.0]
    sums = [0.0] * len(marks)
    for o, v in zip(comp_char_starts, comp_values):
        k = 0
        for j, mpos in enumerate(marks):
            if mpos <= o:
                k = j
            else:
                break
        sums[k] += float(v)
    return sums

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "test1273"], required=True)
    ap.add_argument("--bon", required=True)
    ap.add_argument("--adapter", required=True, help="dir with the trained implicit LoRA")
    ap.add_argument("--spec_dir", default=os.path.join(os.path.dirname(__file__), "splits"))
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--beta", type=float, default=None, help="override; default = adapter's train beta")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=1600)
    ap.add_argument("--max_traj_per_q", type=int, default=0, help="0 = all candidates; else subsample")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    try:
        import torch_npu
    except ImportError:
        pass
    args.device = resolve_device(torch, args.device)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    beta = args.beta
    meta_path = os.path.join(args.adapter, "implicit_meta.json")
    if beta is None and os.path.exists(meta_path):
        beta = json.load(open(meta_path, encoding="utf-8")).get("beta", 0.05)
    beta = beta if beta is not None else 0.05

    qids = load_qids(os.path.join(args.spec_dir, f"{args.split}_qids.json"))
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    tok.padding_side = "right"
    pad_id = tok.pad_token_id

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.adapter).to(args.device).eval()

    def _empty_cache():
        try:
            torch.npu.empty_cache()
        except Exception:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def token_logratios(texts, prompt_lens):
        """For each text (prompt+raw), return (comp_char_starts, comp_logratios) lists per sample.
        comp_char_starts are offsets into `raw` (= text offset − len(prompt))."""
        enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True,
                  truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
        ids = enc.input_ids.to(args.device)
        attn = enc.attention_mask.to(args.device)
        offsets = enc.offset_mapping
        def _tlp(logits, tgt):
            B, L, V = logits.shape
            return -F.cross_entropy(logits.reshape(B * L, V), tgt.reshape(B * L), reduction="none").reshape(B, L)
        with torch.no_grad():
            tgt = ids[:, 1:]
            lp_t = _tlp(model(input_ids=ids, attention_mask=attn).logits[:, :-1, :], tgt)
            with model.disable_adapter():
                lp_r = _tlp(model(input_ids=ids, attention_mask=attn).logits[:, :-1, :], tgt)
            diff = (lp_t - lp_r).cpu()
        out = []
        for b in range(ids.size(0)):
            n_valid = int(attn[b].sum().item())
            p_chars = prompt_lens[b]
            starts, vals = [], []
            for i in range(1, n_valid):
                cs = int(offsets[b][i][0])
                if cs >= p_chars:
                    starts.append(cs - p_chars)
                    vals.append(float(diff[b, i - 1].item()))
            out.append((starts, vals))
        return out

    partial = partial_path(args.out)
    done_qids = load_done_qids(partial)
    if done_qids:
        print(f"resume: {len(done_qids)} questions already scored in {os.path.basename(partial)}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pf = open(partial, "a", encoding="utf-8")

    def score_question(qid, gt, prompt, trajs):
        """score ALL trajectories of ONE question, batched WITHIN the question (so the question is
        atomic for resume). Identical scoring to before — only the batch no longer spans questions."""
        q_records = []
        bt, bm, bp = [], [], []
        def _flush():
            if not bt:
                return
            results = token_logratios(bt, bp)
            for (starts, vals), (tidx, is_corr, raw) in zip(results, bm):
                step_sums = segment_step_sums(raw, starts, vals)
                step_scores = [beta * s for s in step_sums]
                score = min(step_scores) if step_scores else 0.0
                q_records.append({"qid": int(qid), "traj_idx": int(tidx), "is_correct": bool(is_corr),
                                  "n_steps": len(step_scores), "score": float(score),
                                  "step_scores": [float(x) for x in step_scores]})
            bt.clear(); bm.clear(); bp.clear()
            _empty_cache()
        for t in trajs:
            raw = t.get("raw", "")
            if not raw:
                continue
            bt.append(prompt + raw); bp.append(len(prompt))

            strict = strict_option_match(t.get("extracted_answer"), gt)
            bm.append((t.get("traj_idx", -1), strict, raw))
            if len(bt) >= args.batch_size:
                _flush()
        _flush()
        return q_records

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
            prompt = build_prompt(tok, fq)
            trajs = rec.get("trajectories", [])
            if args.max_traj_per_q:
                trajs = trajs[:args.max_traj_per_q]
            q_records = score_question(rec["question_id"], rec.get("gt_answer", ""), prompt, trajs)
            append_question(pf, rec["question_id"], q_records)
            n_scored += 1; n_trajs += len(q_records)
            if n_scored % 25 == 0:
                el = time.time() - t0; rate = n_scored / max(el, 1e-9); done_now = n_done0 + n_scored
                print(f"  {done_now}/{total_q} q (+{n_scored} this run), {n_trajs} trajs | {rate:.2f} q/s "
                      f"elapsed={el/60:.1f}m eta={(total_q - done_now) / max(rate, 1e-9) / 60:.1f}m", flush=True)
    pf.close()

    records = read_partial_records(partial, qids)
    torch.save({"method": "implicit", "split": args.split, "beta": beta,
                "aggregation_default": DEFAULT_AGG, "records": records}, args.out)
    try:
        os.remove(partial)
    except OSError:
        pass
    print(f"implicit done: {total_q} questions ({len(records)} trajectories) -> {args.out}")
    print(f"  score = {DEFAULT_AGG}(step_scores), beta={beta}")

if __name__ == "__main__":
    main()
