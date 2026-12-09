"""Train and evaluate the original two-head table of fusion operators."""

import argparse, glob, json, math, os, sys

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(int(os.environ.get("FUSION_THREADS", "8")))

from losses import safe_logit, top1_margin_loss, soft_min

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

TAU = 0.3
KINDS = ["traj_comp", "traj_gate", "step_comp", "step_gate", "traj_gate_z",
         "traj_free", "step_free", "step_reponly", "step_scoreonly"]

def agg_logit_list(probs, mode):
    l = [safe_logit(p) for p in probs]
    if not l:
        return 0.0
    if mode == "min":
        return min(l)
    if mode == "skip_last_mean":
        return sum(l[:-1]) / (len(l) - 1) if len(l) > 1 else l[0]
    return sum(l) / len(l)

def load_shards(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "shard_*.pt"))):
        shard = torch.load(p, map_location="cpu", weights_only=True)
        if out.keys() & shard.keys():
            raise ValueError(f"duplicate question IDs across feature shards in {d}")
        out.update(shard)
    if not out:
        raise ValueError(f"no question records in {d}/shard_*.pt")
    return out

def build_dataset(bags_path, sh_a, sh_b, agg_a, agg_b, restrict_folds=None):
    """-> list of bags: {qid, fold, labels[T], zA[T], zB[T], la[list of [n]], lb, hA[list of [n,d]], hB}"""
    bags = []
    for l in open(bags_path, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        qid = int(r["qid"])
        if qid not in sh_a or qid not in sh_b:
            continue
        if restrict_folds is not None and r["fold"] not in restrict_folds:
            continue
        ta, tb = sh_a[qid]["trajs"], sh_b[qid]["trajs"]
        labels, zA, zB, la, lb, hA, hB = [], [], [], [], [], [], []
        for t in r["trajs"]:
            ti = int(t["traj_idx"])
            if ti not in ta or ti not in tb:
                continue
            A, B = ta[ti], tb[ti]
            n = min(len(A["step_scores"]), len(B["step_scores"]))
            if n == 0:
                continue
            label = t["label"]
            if label not in (0, 1) or A["label"] != label or B["label"] != label:
                raise ValueError(f"conflicting training outcomes for question {qid}, trajectory {ti}")
            if A["hiddens"].shape[0] < n or B["hiddens"].shape[0] < n:
                raise ValueError(f"missing hidden features for question {qid}, trajectory {ti}")
            labels.append(int(label))
            zA.append(agg_logit_list(A["step_scores"][:n], agg_a))
            zB.append(agg_logit_list(B["step_scores"][:n], agg_b))
            la.append(torch.tensor([safe_logit(p) for p in A["step_scores"][:n]], dtype=torch.float32))
            lb.append(torch.tensor([safe_logit(p) for p in B["step_scores"][:n]], dtype=torch.float32))
            hA.append(A["hiddens"][:n])
            hB.append(B["hiddens"][:n])
        if labels and any(labels) and not all(labels):
            bags.append({"qid": qid, "fold": r["fold"], "labels": labels, "zA": zA, "zB": zB,
                         "la": la, "lb": lb, "hA": hA, "hB": hB})
    return bags

def std_stats(bags):
    """train standardization stats for zA/zB and per-step la/lb."""
    zA = np.array([z for b in bags for z in b["zA"]]); zB = np.array([z for b in bags for z in b["zB"]])
    la = np.concatenate([t.numpy() for b in bags for t in b["la"]])
    lb = np.concatenate([t.numpy() for b in bags for t in b["lb"]])
    f = lambda x: (float(x.mean()), float(x.std() + 1e-6))
    return {"zA": f(zA), "zB": f(zB), "la": f(la), "lb": f(lb)}

def prep_bag(bag):
    """Cache float32 step features and mean-pooled trajectory features for one question."""
    if "hbar" in bag:
        return bag
    bag["tzA"] = torch.tensor(bag["zA"], dtype=torch.float32)
    bag["tzB"] = torch.tensor(bag["zB"], dtype=torch.float32)
    bag["hbar"] = torch.stack([torch.cat([a.float().mean(0), b.float().mean(0)])
                               for a, b in zip(bag["hA"], bag["hB"])])
    bag["hcat"] = [torch.cat([a.float(), b.float()], dim=-1)
                   for a, b in zip(bag["hA"], bag["hB"])]
    del bag["hA"], bag["hB"]
    return bag

class GateMLP(nn.Module):
    def __init__(self, dim, hid=96, drop=0.3, raw=False):

        super().__init__()
        self.raw = raw
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hid), nn.ReLU(),
                                 nn.Dropout(drop), nn.Linear(hid, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        out = torch.clamp(self.net(x), -5, 5).squeeze(-1)
        return out if self.raw else torch.sigmoid(out)

class Cell(nn.Module):
    """one 2x2 cell (+ the score-only gate ablation);
    kind in {traj_comp, traj_gate, step_comp, step_gate, traj_gate_z}"""
    def __init__(self, kind, hdim):
        super().__init__()
        self.kind = kind
        if kind in ("traj_comp", "step_comp"):
            self.theta = nn.Parameter(torch.zeros(1))
        elif kind == "traj_gate_z":
            self.mlp = GateMLP(3)
        elif kind in ("traj_free", "step_free"):
            self.mlp = GateMLP(2 * hdim, raw=True)
        elif kind == "step_reponly":
            self.mlp = GateMLP(2 * hdim, raw=True)
        elif kind == "step_scoreonly":
            self.mlp = GateMLP(3, raw=True)
        else:
            self.mlp = GateMLP(2 * hdim)

    def forward(self, bag, st):

        mA, sA = st["zA"]; mB, sB = st["zB"]; ml, sl = st["la"]; mb, sb = st["lb"]
        zA = (bag["tzA"] - mA) / sA; zB = (bag["tzB"] - mB) / sB
        if self.kind == "traj_comp":
            a = torch.sigmoid(self.theta)
            return a * zA + (1 - a) * zB, None
        if self.kind == "traj_gate":
            g = self.mlp(bag["hbar"])
            return g * zA + (1 - g) * zB, g
        if self.kind == "traj_gate_z":
            g = self.mlp(torch.stack([zA, zB, zA - zB], dim=-1))
            return g * zA + (1 - g) * zB, g
        if self.kind == "traj_free":
            r = self.mlp(bag["hbar"])
            return 0.5 * zA + 0.5 * zB + r, r

        S, gs = [], []
        for i in range(len(bag["labels"])):
            la = (bag["la"][i] - ml) / sl; lb = (bag["lb"][i] - mb) / sb
            if self.kind == "step_comp":
                a = torch.sigmoid(self.theta)
                z = a * la + (1 - a) * lb
            elif self.kind == "step_free":
                r = self.mlp(bag["hcat"][i])
                z = 0.5 * la + 0.5 * lb + r
                gs.append(r.detach())
            elif self.kind == "step_reponly":
                r = self.mlp(bag["hcat"][i])
                z = r
                gs.append(r.detach())
            elif self.kind == "step_scoreonly":
                r = self.mlp(torch.stack([la, lb, la - lb], dim=-1))
                z = 0.5 * la + 0.5 * lb + r
                gs.append(r.detach())
            else:
                g = self.mlp(bag["hcat"][i])
                z = g * la + (1 - g) * lb
                gs.append(g.detach())
            S.append(soft_min(z, TAU))
        return torch.stack(S), (torch.cat(gs) if gs else None)

def bag_em(cells_S, labels):
    return int(labels[int(torch.argmax(cells_S).item())] == 1)

CHUNK = 16
PAD = 1e4

def make_pack(bags, kind, st, hdim):
    """pre-standardized, pre-concatenated chunks for one cell kind."""
    mA, sA = st["zA"]; mB, sB = st["zB"]; ml, sl = st["la"]; mb, sb = st["lb"]
    packs = []
    for c0 in range(0, len(bags), CHUNK):
        ch = bags[c0:c0 + CHUNK]
        zA = torch.cat([(b["tzA"] - mA) / sA for b in ch])
        zB = torch.cat([(b["tzB"] - mB) / sB for b in ch])
        spans, off = [], 0
        for b in ch:
            spans.append((off, off + len(b["labels"]))); off += len(b["labels"])
        pk = {"zA": zA, "zB": zB, "spans": spans, "labels": [b["labels"] for b in ch]}
        if kind in ("traj_gate", "traj_free"):
            pk["X"] = torch.cat([b["hbar"] for b in ch])
        elif kind == "traj_gate_z":
            pk["X"] = torch.stack([zA, zB, zA - zB], dim=-1)
        elif kind.startswith("step"):
            las = [t for b in ch for t in b["la"]]; lbs = [t for b in ch for t in b["lb"]]
            smax = max(t.numel() for t in las)
            n_tr = len(las)
            la_p = torch.full((n_tr, smax), PAD); lb_p = torch.full((n_tr, smax), PAD)
            for i, (a, b_) in enumerate(zip(las, lbs)):
                la_p[i, :a.numel()] = (a - ml) / sl; lb_p[i, :b_.numel()] = (b_ - mb) / sb
            pk["la"], pk["lb"] = la_p, lb_p
            if kind in ("step_gate", "step_free", "step_reponly", "step_scoreonly"):
                rows = [i for i, a in enumerate(las) for _ in range(a.numel())]
                cols = [j for a in las for j in range(a.numel())]
                pk["rows"] = torch.tensor(rows); pk["cols"] = torch.tensor(cols)
                if kind == "step_scoreonly":
                    la_f = la_p[pk["rows"], pk["cols"]]; lb_f = lb_p[pk["rows"], pk["cols"]]
                    pk["Xs"] = torch.stack([la_f, lb_f, la_f - lb_f], dim=-1)
                else:
                    pk["Xs"] = torch.cat([h for b in ch for h in b["hcat"]])
        packs.append(pk)
    return packs

def pack_scores(cell, pk):
    """-> S [n_trajs_in_chunk] for one pack, plus gate values (or None)."""
    if cell.kind == "traj_comp":
        a = torch.sigmoid(cell.theta)
        return a * pk["zA"] + (1 - a) * pk["zB"], None
    if cell.kind in ("traj_gate", "traj_gate_z"):
        g = cell.mlp(pk["X"])
        return g * pk["zA"] + (1 - g) * pk["zB"], g
    if cell.kind == "traj_free":
        r = cell.mlp(pk["X"])
        return 0.5 * pk["zA"] + 0.5 * pk["zB"] + r, r

    if cell.kind == "step_comp":
        a = torch.sigmoid(cell.theta)
        z = a * pk["la"] + (1 - a) * pk["lb"]
        g = None
    elif cell.kind == "step_free":
        rs = cell.mlp(pk["Xs"])
        z = torch.full_like(pk["la"], PAD)
        rows, cols = pk["rows"], pk["cols"]
        z[rows, cols] = 0.5 * pk["la"][rows, cols] + 0.5 * pk["lb"][rows, cols] + rs
        g = rs
    elif cell.kind == "step_reponly":
        rs = cell.mlp(pk["Xs"])
        z = torch.full_like(pk["la"], PAD)
        rows, cols = pk["rows"], pk["cols"]
        z[rows, cols] = rs
        g = rs
    elif cell.kind == "step_scoreonly":
        rs = cell.mlp(pk["Xs"])
        z = torch.full_like(pk["la"], PAD)
        rows, cols = pk["rows"], pk["cols"]
        z[rows, cols] = 0.5 * pk["la"][rows, cols] + 0.5 * pk["lb"][rows, cols] + rs
        g = rs
    else:
        gs = cell.mlp(pk["Xs"])
        z = torch.full_like(pk["la"], PAD)
        rows, cols = pk["rows"], pk["cols"]
        z[rows, cols] = gs * pk["la"][rows, cols] + (1 - gs) * pk["lb"][rows, cols]
        g = gs
    w = torch.softmax(-z / TAU, dim=1)
    return (w * torch.where(z >= PAD / 2, torch.zeros_like(z), z)).sum(1), g

def pack_loss(S, pk):
    losses = []
    for (s0, s1), labels in zip(pk["spans"], pk["labels"]):
        l = top1_margin_loss(S[s0:s1], labels)
        if l is not None:
            losses.append(l)
    return torch.stack(losses).mean() if losses else None

def pack_em(S, pk):
    return [int(labels[int(torch.argmax(S[s0:s1]).item())] == 1)
            for (s0, s1), labels in zip(pk["spans"], pk["labels"])]

def train_cell(kind, tr_packs, va_packs, st, hdim, epochs=30, lr=None, seed=0,
               fixed_epochs=None):
    """Fit on training bags. For the final refit, use the epoch count chosen across folds."""
    torch.manual_seed(seed)
    cell = Cell(kind, hdim)

    lr = lr or (0.2 if kind.endswith("comp") else 3e-3)
    opt = torch.optim.Adam(cell.parameters(), lr=lr, foreach=False)
    if fixed_epochs is not None:
        for ep in range(max(int(fixed_epochs), 1)):
            cell.train()
            for pk in tr_packs:
                S, _ = pack_scores(cell, pk)
                loss = pack_loss(S, pk)
                if loss is None:
                    continue
                opt.zero_grad(); loss.backward(); opt.step()
        cell.eval()
        return cell, 0.0, int(fixed_epochs)
    best_va, best_state, patience, best_ep = -1, None, 0, 0
    for ep in range(epochs):
        cell.train()
        for pk in tr_packs:
            S, _ = pack_scores(cell, pk)
            loss = pack_loss(S, pk)
            if loss is None:
                continue
            opt.zero_grad(); loss.backward(); opt.step()
        cell.eval()
        with torch.no_grad():
            em = (np.mean([e for pk in va_packs for e in pack_em(pack_scores(cell, pk)[0], pk)])
                  if va_packs else 0.0)
        if em > best_va:
            best_va, best_state, patience, best_ep = \
                em, {k: v.clone() for k, v in cell.state_dict().items()}, 0, ep
        else:
            patience += 1
            if patience >= 6:
                break
    if best_state:
        cell.load_state_dict(best_state)
    return cell, best_va, best_ep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bags", help="training question bags")
    ap.add_argument("--hidden_a", help="first head's training feature shards")
    ap.add_argument("--hidden_b", help="second head's training feature shards")
    ap.add_argument("--agg_a", choices=["min", "skip_last_mean", "mean"])
    ap.add_argument("--agg_b", choices=["min", "skip_last_mean", "mean"])
    ap.add_argument("--cells", nargs="+", choices=KINDS, default=KINDS,
                    help="fusion configurations to fit or evaluate (default: all six cells and three ablations)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eval_test", nargs=2, metavar=("TEST_A", "TEST_B"), default=None,
                    help="test1273 hidden shard dirs for head A and B -> final Sel-Acc report")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_only", action="store_true",
                    help="evaluate previously saved cells on the supplied test shards")
    ap.add_argument("--report_name", default="test_report.md")
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("--epochs must be positive")
    if args.eval_only and not args.eval_test:
        ap.error("--eval_only requires --eval_test TEST_A TEST_B")
    if not args.eval_only and not all((args.bags, args.hidden_a, args.hidden_b)):
        ap.error("training requires --bags, --hidden_a and --hidden_b")
    if len(set(args.cells)) != len(args.cells):
        ap.error("duplicate entries in --cells")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.eval_only:
        missing = [k for k in args.cells if not os.path.isfile(os.path.join(args.out_dir, f"cell_{k}.pt"))]
        if missing:
            ap.error(f"missing requested checkpoints {missing}; use --cells to evaluate a subset")
        ck0 = torch.load(os.path.join(args.out_dir, f"cell_{args.cells[0]}.pt"),
                         map_location="cpu", weights_only=True)
        st = ck0["stats"]
        if ((args.agg_a and args.agg_a != ck0["agg_a"]) or
                (args.agg_b and args.agg_b != ck0["agg_b"])):
            ap.error("evaluation aggregation must match the checkpoint")
        args.agg_a, args.agg_b = ck0["agg_a"], ck0["agg_b"]
        bags = None
    else:
        args.agg_a = args.agg_a or "skip_last_mean"
        args.agg_b = args.agg_b or "min"
        sh_a, sh_b = load_shards(args.hidden_a), load_shards(args.hidden_b)
        bags = build_dataset(args.bags, sh_a, sh_b, args.agg_a, args.agg_b)
        if not bags or {b["fold"] for b in bags} != set(range(5)):
            ap.error("five training folds with mixed-outcome bags are required after alignment")
        hdim = bags[0]["hA"][0].shape[-1]
        print(f"bags={len(bags)} hdim={hdim}", flush=True)
        st = std_stats(bags)
        bags = [prep_bag(b) for b in bags]
        print("float32 features precomputed (one-time)", flush=True)

    report = {}
    rp_path = os.path.join(args.out_dir, "train_report.json")
    if os.path.exists(rp_path):
        with open(rp_path, encoding="utf-8") as f:
            report.update(json.load(f))
    for kind in (args.cells if not args.eval_only else []):
        if os.path.exists(os.path.join(args.out_dir, f"cell_{kind}.pt")):
            ck = torch.load(os.path.join(args.out_dir, f"cell_{kind}.pt"), map_location="cpu", weights_only=True)
            if (ck.get("stats") != st or ck.get("seed") != args.seed or ck.get("epochs") != args.epochs
                    or ck.get("agg_a") != args.agg_a or ck.get("agg_b") != args.agg_b
                    or kind not in report):
                ap.error(f"incompatible or incomplete prior fit for {kind}; select a fresh --out_dir")
            print(f"[{kind}] reusing saved fit", flush=True)
            continue
        import time as _t
        oof = []
        gstats = []
        best_eps = []
        for fold in range(5):
            t0 = _t.time()
            tr = [b for b in bags if b["fold"] != fold]; va = [b for b in bags if b["fold"] == fold]
            tr_p = make_pack(tr, kind, st, hdim); va_p = make_pack(va, kind, st, hdim)
            cell, fold_va, fold_ep = train_cell(kind, tr_p, va_p, st, hdim, args.epochs, seed=args.seed)
            best_eps.append(fold_ep)
            with torch.no_grad():
                for pk in va_p:
                    S, g = pack_scores(cell, pk)
                    oof.extend(pack_em(S, pk))
                    if g is not None:
                        gstats.append((float(g.float().mean()), float(g.float().std())))
            print(f"  [{kind}] fold {fold} done in {_t.time()-t0:.0f}s (val {fold_va:.3f}, best-ep {fold_ep})",
                  flush=True)
        oof_em = float(np.mean(oof))
        gm = (float(np.mean([x[0] for x in gstats])), float(np.mean([x[1] for x in gstats]))) if gstats else None

        refit_eps = int(np.median(best_eps)) + 1
        all_p = make_pack(bags, kind, st, hdim)
        final, _, _ = train_cell(kind, all_p, None, st, hdim, seed=args.seed,
                                 fixed_epochs=refit_eps)
        print(f"  [{kind}] refit on all bags for {refit_eps} epochs (fold best-eps {best_eps})", flush=True)
        torch.save({"kind": kind, "state": final.state_dict(), "stats": st,
                    "agg_a": args.agg_a, "agg_b": args.agg_b, "tau": TAU,
                    "refit_epochs": refit_eps, "seed": args.seed, "epochs": args.epochs},
                   os.path.join(args.out_dir, f"cell_{kind}.pt"))
        alpha = float(torch.sigmoid(final.theta).item()) if kind.endswith("comp") else None
        report[kind] = {"oof_em": oof_em, "g_mean_std": gm, "alpha": alpha}
        with open(rp_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        print(f"[{kind}] OOF-EM={oof_em:.4f}" +
              (f"  alpha={alpha:.3f}" if alpha is not None else "") +
              (f"  g_mean={gm[0]:.3f} g_std={gm[1]:.3f}"
               if gm else ""), flush=True)

    if not args.eval_only:

        for name, key, agg in [("headA", "zA", args.agg_a), ("headB", "zB", args.agg_b)]:
            em = float(np.mean([bag_em(torch.tensor(b[key]), b["labels"]) for b in bags]))
            report[name] = {"oof_em": em}
            print(f"[{name} ({agg})] bag-EM={em:.4f}", flush=True)
        with open(os.path.join(args.out_dir, "train_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)

    if args.eval_test:
        ta, tb = load_shards(args.eval_test[0]), load_shards(args.eval_test[1])
        if set(ta) != set(tb):
            raise ValueError("the two test feature caches cover different question IDs")
        qids = sorted(ta)
        for qid in qids:
            a, b = ta[qid]["trajs"], tb[qid]["trajs"]
            if not a or set(a) != set(b):
                raise ValueError(f"unaligned test candidate IDs for question {qid}")
            for tid, left in a.items():
                right = b[tid]
                n = min(len(left["step_scores"]), len(right["step_scores"]))
                if left["label"] not in (0, 1) or left["label"] != right["label"]:
                    raise ValueError(f"conflicting test labels for question {qid}, trajectory {tid}")
                if n < 1 or min(left["hiddens"].shape[0], right["hiddens"].shape[0]) < n:
                    raise ValueError(f"missing features for question {qid}, trajectory {tid}")
        hdim = next(iter(ta[qids[0]]["trajs"].values()))["hiddens"].shape[-1]
        rows = ["| cell | Sel-Acc |", "|---|---|"]
        picks = {}
        for kind in args.cells + ["headA", "headB"]:
            if kind in ("headA", "headB"):
                cell = None
            else:
                ck_path = os.path.join(args.out_dir, f"cell_{kind}.pt")
                if not os.path.exists(ck_path):
                    print(f"  [{kind}] no checkpoint in {args.out_dir} -> skip", flush=True)
                    continue
                ck = torch.load(ck_path, map_location="cpu", weights_only=True)
                if (ck["stats"] != st or ck["agg_a"] != args.agg_a or ck["agg_b"] != args.agg_b
                        or ck["kind"] != kind):
                    raise ValueError(f"checkpoint {kind} belongs to a different fusion setup")
                cell = Cell(kind, hdim); cell.load_state_dict(ck["state"]); cell.eval()
            hits, pk = [], {}
            for q in qids:
                trajs = sorted(set(ta[q]["trajs"]) & set(tb[q]["trajs"]))
                if not trajs:
                    continue
                ns = [min(len(ta[q]["trajs"][t]["step_scores"]), len(tb[q]["trajs"][t]["step_scores"]))
                      for t in trajs]
                bag = {"labels": [ta[q]["trajs"][t]["label"] for t in trajs],
                       "zA": [agg_logit_list(ta[q]["trajs"][t]["step_scores"][:n], args.agg_a)
                              for t, n in zip(trajs, ns)],
                       "zB": [agg_logit_list(tb[q]["trajs"][t]["step_scores"][:n], args.agg_b)
                              for t, n in zip(trajs, ns)],
                       "la": [torch.tensor([safe_logit(p) for p in ta[q]["trajs"][t]["step_scores"][:n]])
                              for t, n in zip(trajs, ns)],
                       "lb": [torch.tensor([safe_logit(p) for p in tb[q]["trajs"][t]["step_scores"][:n]])
                              for t, n in zip(trajs, ns)],
                       "hA": [ta[q]["trajs"][t]["hiddens"][:n] for t, n in zip(trajs, ns)],
                       "hB": [tb[q]["trajs"][t]["hiddens"][:n] for t, n in zip(trajs, ns)]}
                bag = prep_bag(bag)
                with torch.no_grad():
                    if kind == "headA":
                        S = torch.tensor(bag["zA"])
                    elif kind == "headB":
                        S = torch.tensor(bag["zB"])
                    else:
                        S, _ = cell(bag, st)
                win = int(torch.argmax(S).item())
                hits.append(int(bag["labels"][win] == 1)); pk[q] = hits[-1]
            acc = float(np.mean(hits))
            rows.append(f"| {kind} | {acc:.4f} |"); picks[kind] = pk
            print(f"TEST [{kind}] Sel-Acc={acc:.4f} (n={len(hits)})", flush=True)

        with open(os.path.join(args.out_dir, args.report_name), "w", encoding="utf-8") as f:
            f.write("\n".join(rows))

        picks_name = ("test_picks.json" if args.report_name == "test_report.md"
                      else os.path.splitext(args.report_name)[0] + "_picks.json")
        with open(os.path.join(args.out_dir, picks_name), "w", encoding="utf-8") as f:
            json.dump({k: {str(q): int(v) for q, v in p.items()} for k, p in picks.items()}, f)
        print(f"per-question correctness indicators -> {os.path.join(args.out_dir, picks_name)}", flush=True)

if __name__ == "__main__":
    main()
