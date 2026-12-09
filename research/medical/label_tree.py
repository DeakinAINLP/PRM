"""Produce step-level targets using Monte Carlo tree search and value back-up."""

import argparse, json, math, os, sys, time
from pathlib import Path

from trajectory import parse_trajectory, build_cumulative_prefix, extract_answer
from answers import exact_match

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

class Node:
    __slots__ = ("steps", "parent", "children", "N", "W", "terminal", "reward")

    def __init__(self, steps, parent=None):
        self.steps = steps
        self.parent = parent
        self.children = []
        self.N = 0
        self.W = 0.0
        self.terminal = False
        self.reward = None

    def q(self):
        return self.W / self.N if self.N else 0.0

def select(root, B, c_uct, D_max):
    """UCT descent until a node that is not fully expanded (<B children), terminal, or at the depth cap."""
    node, path = root, [root]
    while (not node.terminal) and len(node.steps) < D_max and node.children and len(node.children) >= B:
        node = max(node.children, key=lambda ch: ch.q() + c_uct * math.sqrt(math.log(node.N + 1) / (ch.N + 1)))
        path.append(node)
    return node, path

def gen_prompt(fmt_prompt, fq, node):
    """generation context = chat prompt + the node's reasoning prefix in the policy's 'Step N:' format."""
    if not node.steps:
        return fmt_prompt(fq)
    return fmt_prompt(fq) + build_cumulative_prefix(node.steps, len(node.steps))

def expand_and_backup(node, path, text, gt, options, D_max):
    """EXPAND the selected node with the first new step of `text`, SIMULATE via that continuation's terminal
    answer (reward r in {0,1}), and BACKUP r along the selection path + the new child."""
    r = 1.0 if exact_match(extract_answer(text), gt, options=options) else 0.0
    bp = path
    if (not node.terminal) and len(node.steps) < D_max:
        new_steps = parse_trajectory(text)
        if new_steps:
            body = new_steps[0]
            child = next((ch for ch in node.children if ch.steps and ch.steps[-1] == body), None)
            if child is None:
                child = Node(node.steps + [body], node)
                if extract_answer(body) is not None or len(child.steps) >= D_max:
                    child.terminal = True
                    child.reward = r
                node.children.append(child)
            bp = path + [child]
    for nd in bp:
        nd.N += 1
        nd.W += r
    return r

def build_tree(fq, gt, options, generate_one, N_sim, B, D_max, c_uct, fmt_prompt):
    """single-tree driver (used by the unit test with a stub generate_one)."""
    root = Node([])
    for _ in range(N_sim):
        node, path = select(root, B, c_uct, D_max)
        if node.terminal:
            r = node.reward if node.reward is not None else 0.0
            for nd in path:
                nd.N += 1; nd.W += r
            continue
        text = generate_one(gen_prompt(fmt_prompt, fq, node))
        expand_and_backup(node, path, text, gt, options, D_max)
    return root

def emit_rows(qid, fq, root):
    """one reachability row per visited non-root node; target = node value Q = W/N."""
    rows, tc = [], [0]

    def walk(node):
        for ch in node.children:
            if ch.N >= 1:
                rows.append({"qid": int(qid), "traj_idx": tc[0], "depth": len(ch.steps),
                             "full_question": fq, "prefix_full": "\n".join(str(s) for s in ch.steps),
                             "target": float(ch.q())})
                tc[0] += 1
            walk(ch)

    walk(root)
    return rows

def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(int(json.loads(line)["qid"]))
                except Exception:
                    continue
    return done

def label_batch(batch, backend, N_sim, B, D_max, c_uct, temperature, top_p, max_tokens):
    """batched MCTS: advance R trees in lockstep, 1 simulation each per round, batching the R generates."""
    trees = [Node([]) for _ in batch]
    sp = backend.SamplingParams(n=1, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
    for _ in range(N_sim):
        prompts, sels = [], []
        for tree, b in zip(trees, batch):
            node, path = select(tree, B, c_uct, D_max)
            if node.terminal:
                r = node.reward if node.reward is not None else 0.0
                for nd in path:
                    nd.N += 1; nd.W += r
                continue
            prompts.append(gen_prompt(backend.format_prompt, b["fq"], node))
            sels.append((node, path, b))
        if prompts:
            outs = backend.llm.generate(prompts, sp, use_tqdm=False)
            for (node, path, b), out in zip(sels, outs):
                expand_and_backup(node, path, out.outputs[0].text, b["gt"], b["options"], D_max)
    return trees

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bon", required=True, help="train BoN jsonl (question source for the trees)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--N_sim", type=int, default=24)
    ap.add_argument("--B", type=int, default=4, help="max children per node (branching)")
    ap.add_argument("--D_max", type=int, default=6, help="max tree depth (steps)")
    ap.add_argument("--c_uct", type=float, default=1.25)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--max_model_len", type=int, default=2048)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--batch_questions", type=int, default=24, help="trees advanced in lockstep per round")
    ap.add_argument("--max_rows", type=int, default=16000, help="stop once this many node rows are emitted (budget)")
    ap.add_argument("--max_questions", type=int, default=0, help="cap on #questions (0 = until max_rows)")
    args = ap.parse_args()

    done = load_done(args.out)
    from generate import VLLMBackend
    backend = VLLMBackend(args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                          gpu_memory_utilization=args.gpu_memory_utilization)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    from record_io import repair_trailing_newline
    repair_trailing_newline(args.out)
    out_f = open(args.out, "a", encoding="utf-8")
    n_rows = sum(1 for _ in open(args.out, encoding="utf-8")) if os.path.exists(args.out) else 0
    n_q = len(done)
    t0 = time.time()

    def flush(batch):
        nonlocal n_rows, n_q
        trees = label_batch(batch, backend, args.N_sim, args.B, args.D_max, args.c_uct,
                            args.temperature, args.top_p, args.max_tokens)
        for tree, b in zip(trees, batch):
            for r in emit_rows(b["qid"], b["fq"], tree):
                out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_rows += 1
            n_q += 1
        out_f.flush()
        el = time.time() - t0
        print(f"  {n_q} trees, {n_rows}/{args.max_rows} rows | {n_q/max(el,1e-9)*60:.1f} trees/min "
              f"elapsed={el/60:.1f}m", flush=True)

    batch, stop = [], False
    with open(args.bon, encoding="utf-8") as f:
        for line in f:
            if stop or not line.strip():
                continue
            rec = json.loads(line)
            qid = int(rec["question_id"])
            if qid in done:
                continue
            batch.append({"qid": qid, "fq": rec.get("full_question", rec["question"]),
                          "gt": rec.get("gt_answer", ""), "options": rec.get("options", [])})
            if len(batch) >= args.batch_questions:
                flush(batch); batch = []
                if n_rows >= args.max_rows or (args.max_questions and n_q >= args.max_questions):
                    stop = True
    if batch and not stop:
        flush(batch)
    out_f.close()

    Path(args.out + ".done").write_text(f"{n_q} trees, {n_rows} rows\n", encoding="utf-8")
    print(f"tree labels done: {n_q} trees, {n_rows} rows -> {args.out}", flush=True)

if __name__ == "__main__":
    main()
