"""Extract scalar scores and the matching hidden vectors for fusion."""

from device import resolve_device

from answers import strict_option_match

import argparse, json, os, sys

from formats import build_vmc_prompt
from formats import format_input_with_evidence

SHARD_Q = 50

def load_bags(path):
    """-> {qid: set(traj_idx)} (None means: take first 32 trajs — the test1273 mode)"""
    sel = {}
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            sel[int(r["qid"])] = set(int(t["traj_idx"]) for t in r["trajs"])
    return sel

def check_shard(shard, expected, selection, candidate_cap):
    if shard.keys() != set(expected):
        raise ValueError("feature shard does not contain exactly the requested questions")
    for qid, question in shard.items():
        trajectories = question["trajs"]
        wanted = selection[qid]
        wanted = set(range(candidate_cap)) if wanted is None else wanted
        if trajectories.keys() != wanted:
            raise ValueError(f"feature shard has incomplete candidate slots for question {qid}")
        for tid, row in trajectories.items():
            n = len(row["step_scores"])
            if not n or row["hiddens"].ndim != 2 or row["hiddens"].shape[0] != n:
                raise ValueError(f"unaligned step features for question {qid}, trajectory {tid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head_type", choices=["correctness", "reachability"], required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--bon", required=True)
    ap.add_argument("--bags", default=None, help="fusion_bags.jsonl (train mode)")
    ap.add_argument("--split", default=None,

                    help="qid-split mode (BoN-32) — alternative to --bags")
    ap.add_argument("--spec_dir", default=os.path.join(os.path.dirname(__file__), "splits"))
    ap.add_argument("--max_traj_per_q", type=int, default=32, help="split mode only")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1280)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    if bool(args.bags) == bool(args.split):
        ap.error("choose exactly one of --bags and --split")

    if args.bags:
        sel = load_bags(args.bags)
    else:
        with open(os.path.join(args.spec_dir, f"{args.split}_qids.json"), encoding="utf-8") as f:
            sel = {int(q): None for q in json.load(f)["qids"]}
    os.makedirs(args.out_dir, exist_ok=True)
    qids_sorted = sorted(sel)
    shard_of = {q: i // SHARD_Q for i, q in enumerate(qids_sorted)}
    n_shards = (len(qids_sorted) + SHARD_Q - 1) // SHARD_Q
    if not qids_sorted or args.max_traj_per_q < 1:
        ap.error("features require nonempty question IDs and a positive candidate cap")
    import torch
    done_shards = set()
    for s in range(n_shards):
        shard_path = os.path.join(args.out_dir, f"shard_{s:04d}.pt")
        if os.path.exists(shard_path):
            saved = torch.load(shard_path, map_location="cpu", weights_only=True, mmap=True)
            check_shard(saved, qids_sorted[s * SHARD_Q:(s + 1) * SHARD_Q], sel, args.max_traj_per_q)
            del saved
            done_shards.add(s)
    print(f"{args.head_type}: {len(qids_sorted)} questions -> {n_shards} shards "
          f"({len(done_shards)} already done) -> {args.out_dir}", flush=True)
    if len(done_shards) == n_shards:
        print("all shards complete -> nothing to do (model not loaded)", flush=True)
        return

    try:
        import torch_npu
    except ImportError:
        pass
    args.device = resolve_device(torch, args.device)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from scalar_head import MLPHead

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    tok.padding_side = "right"
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.adapter).to(args.device).eval()
    encoder = model.base_model.model.model
    mlp = MLPHead(model.config.hidden_size, 256, use_sigmoid=True).to(args.device).to(torch.bfloat16)
    mlp.load_state_dict(torch.load(os.path.join(args.adapter, "mlp_head.pt"), map_location=args.device, weights_only=True))
    mlp.eval()

    def _empty_cache():
        try:
            torch.npu.empty_cache()
        except Exception:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    @torch.no_grad()
    def score_texts(texts):
        """-> (scores list, pooled last-token hiddens [B, d] bf16 cpu)"""
        enc = tok(texts, add_special_tokens=False, return_tensors="pt", truncation=True,
                  max_length=args.max_len, padding=True)
        ids = enc.input_ids.to(args.device); attn = enc.attention_mask.to(args.device)
        h = encoder(input_ids=ids, attention_mask=attn).last_hidden_state
        last = attn.sum(dim=1) - 1
        pooled = h[torch.arange(h.size(0), device=h.device), last]
        sc = mlp(pooled).squeeze(-1).float().cpu().tolist()
        return sc, pooled.to(torch.bfloat16).cpu()

    def build_text(fq, prefix, evidence):
        if args.head_type == "correctness":
            return format_input_with_evidence(fq, prefix, evidence[: args.top_k])
        return build_vmc_prompt(fq, prefix)

    import time

    shard_sizes = {}
    for q in qids_sorted:
        shard_sizes[shard_of[q]] = shard_sizes.get(shard_of[q], 0) + 1
    bufs = {}
    n_done, t0 = 0, time.time()

    def write_shard(s):
        data = bufs.pop(s)
        check_shard(data, qids_sorted[s * SHARD_Q:(s + 1) * SHARD_Q], sel, args.max_traj_per_q)
        destination = os.path.join(args.out_dir, f"shard_{s:04d}.pt")
        torch.save(data, destination + ".tmp")
        os.replace(destination + ".tmp", destination)
        done_shards.add(s)

    existing_shards = set(done_shards)
    seen = set()
    with open(args.bon, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = int(rec["question_id"])
            if qid not in sel or shard_of[qid] in existing_shards:
                continue
            if qid in seen:
                raise ValueError(f"duplicate candidate-pool question {qid}")
            seen.add(qid)
            s = shard_of[qid]
            fq = rec.get("full_question", rec["question"])
            gt = str(rec.get("gt_answer", "")).upper()
            evidence = list(rec.get("related_docs", []))
            trajs = rec.get("trajectories", [])
            want = sel[qid]
            if want is None:
                trajs = trajs[: args.max_traj_per_q]
            else:
                trajs = [t for t in trajs if int(t.get("traj_idx", -1)) in want]
            entry = {"gt": gt, "trajs": {}}
            for t in trajs:
                steps = t.get("steps", [])
                if not steps:
                    continue
                texts = [build_text(fq, "\n".join(str(x) for x in steps[: i + 1]), evidence)
                         for i in range(len(steps))]
                scores, hiddens = [], []
                for b in range(0, len(texts), args.batch_size):
                    sc, hh = score_texts(texts[b: b + args.batch_size])
                    scores.extend(sc); hiddens.append(hh)
                entry["trajs"][int(t.get("traj_idx", -1))] = {
                    "label": 1 if strict_option_match(t.get("extracted_answer"), gt) else 0,
                    "step_scores": [float(x) for x in scores],
                    "hiddens": torch.cat(hiddens, dim=0),
                }
            bufs.setdefault(s, {})[qid] = entry
            if len(bufs[s]) == shard_sizes[s]:
                write_shard(s)
            n_done += 1
            _empty_cache()
            if n_done % 25 == 0:
                el = time.time() - t0; rate = n_done / max(el, 1e-9)
                remain = len(qids_sorted) - sum(shard_sizes[s] for s in existing_shards) - n_done
                print(f"  {n_done} q this run | {rate:.3f} q/s eta={remain/max(rate,1e-9)/60:.0f}m", flush=True)
    if len(done_shards) != n_shards:
        missing = [q for q in qids_sorted if q not in seen and shard_of[q] not in existing_shards]
        raise ValueError(f"candidate pool is missing {len(missing)} required questions "
                         f"(first IDs: {missing[:5]})")
    print(f"done: {n_done} questions scored (+{len(existing_shards)} shards pre-existing) -> {args.out_dir}", flush=True)

if __name__ == "__main__":
    main()
