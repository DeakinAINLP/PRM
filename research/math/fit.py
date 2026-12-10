"""Fit and evaluate hidden-vector Residual fusion on aligned mathematical candidates."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import file_id, publish
from prm_runtime import HIDDEN_WIDTH


def feature_sources(root):
    """Record the source snapshots when reading prepare.py's feature files."""
    sources = {}
    for head in HIDDEN_WIDTH:
        path = root / head / ".run"
        if path.is_file():
            stamp = json.loads(path.read_text())
            digest = stamp.get("weights_and_tokenizer_sha256")
            if (stamp.get("action") != "score" or stamp.get("head") != head
                    or not isinstance(digest, str) or len(digest) != 64
                    or any(ch not in "0123456789abcdef" for ch in digest)):
                raise ValueError(f"Invalid feature signature for {head}")
            sources[head] = (stamp["format"], digest)
    if sources and set(sources) != set(HIDDEN_WIDTH):
        raise ValueError("Missing feature signature for one of the two heads")
    return sources


def bags_from(features, manifest, moments=None):
    """Manifest order defines the question order for seeded minibatch shuffling."""
    bags = []
    seen = set()
    sums, squares = np.zeros(2), np.zeros(2)
    step_count = 0
    with manifest.open() as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            uid, labels = record["question_id"], record["correct"]
            if uid in seen or len(labels) != 16 or any(type(v) not in (int, bool) or v not in (0, 1) for v in labels):
                raise ValueError(f"Duplicate question ID or invalid 16-candidate outcome vector: {uid}")
            seen.add(uid)
            hidden, raw, offsets = [], [], None
            for head, width in HIDDEN_WIDTH.items():
                path = features / head / (file_id(uid) + ".npz")
                with np.load(path, allow_pickle=False) as ftr:
                    if str(ftr["question_id"]) != uid or str(ftr["pool_id"]) != record["pool_id"] or str(ftr["head"]) != head:
                        raise ValueError(f"Unaligned question, head, labels or candidate pool: {uid}")
                    steps = ftr["offsets"]
                    if (steps.dtype != np.int64 or steps.shape != (17,) or steps[0] != 0
                            or np.any(np.diff(steps) <= 0) or (offsets is not None and not np.array_equal(steps, offsets))):
                        raise ValueError(f"Unaligned candidate step boundaries: {uid}")
                    offsets = steps
                    h, prob = ftr["hidden"], ftr["probabilities"].astype(np.float64)
                    if (h.shape != (steps[-1], width) or h.dtype != np.uint16 or prob.shape != (steps[-1],)
                            or not np.isfinite(prob).all() or not ((prob >= 0) & (prob <= 1)).all()
                            or not np.isfinite((h.astype(np.uint32) << 16).view(np.float32)).all()):
                        raise ValueError(f"Invalid hidden vectors or probabilities for {head}: {uid}")
                    hidden.append(h)
                    prob = np.clip(prob, 1e-6, 1 - 1e-6)
                    raw.append(np.log(prob) - np.log1p(-prob))
            logits = np.stack(raw, axis=-1)
            sums += logits.sum(0)
            squares += np.square(logits).sum(0)
            step_count += len(logits)
            bags.append(dict(uid=uid, hidden=np.concatenate(hidden, -1), raw=logits, offsets=offsets.tolist(),
                             labels=torch.tensor(labels, dtype=torch.bool)))
    if not bags:
        raise ValueError(f"Empty manifest: {manifest}")
    if moments is None:
        mean = sums / step_count
        std = np.sqrt(squares / step_count - mean * mean)
        if not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("Both PRMs need finite, nonzero training-set score variance")
        moments = {"mean": mean.tolist(), "std": std.tolist()}
    for bag in bags:
        standard = (bag.pop("raw") - np.asarray(moments["mean"])) / np.asarray(moments["std"])
        bag["scalar"] = torch.from_numpy(standard.astype("float32"))
    return bags, moments


def batch(bags, indices):
    selected = [bags[i] for i in indices]
    lengths = [b["offsets"][j+1] - b["offsets"][j] for b in selected for j in range(16)]
    hidden_bits = np.concatenate([b["hidden"] for b in selected])
    hidden = torch.from_numpy((hidden_bits.astype(np.uint32) << 16).view(np.float32))
    scalar = torch.cat([b["scalar"] for b in selected])
    rows = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    cols = torch.cat([torch.arange(n) for n in lengths])
    mask = torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]
    labels = torch.stack([b["labels"] for b in selected])
    return hidden, scalar, rows, cols, mask, labels


class ResidualFusion(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.cell = cell
        width = sum(HIDDEN_WIDTH.values())
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(96, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, packed):
        hidden, scalar, rows, cols, mask, labels = packed
        if self.cell == "joint":
            base = scalar.mean(-1)
        else:
            hidden = hidden.clone()
            boundary = HIDDEN_WIDTH["qwen_prm"]
            if self.cell == "qwen_only":
                hidden[:, boundary:] = 0
                base = scalar[:, 0]
            else:
                hidden[:, :boundary] = 0
                base = scalar[:, 1]
        residual = self.net(hidden).squeeze(-1).clamp(-5, 5)
        steps = torch.zeros(mask.shape, dtype=base.dtype).index_put((rows, cols), base + residual)
        weights = torch.softmax((-steps / 0.3).masked_fill(~mask, -torch.inf), -1)
        return (weights * steps.masked_fill(~mask, 0)).sum(-1).reshape(labels.shape)


def pair_loss(scores, labels):
    valid = labels[:, :, None] & ~labels[:, None, :]
    diff = scores[:, None, :] - scores[:, :, None]
    per_question = F.softplus(diff).masked_fill(~valid, 0).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    return per_question.mean()


@torch.no_grad()
def predict(model, bags):
    model.eval()
    rows = []
    for start in range(0, len(bags), 16):
        indices = range(start, min(start + 16, len(bags)))
        packed = batch(bags, indices)
        scores = model(packed)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite fusion score")
        chosen = scores.argmax(-1)
        hits = packed[-1].gather(1, chosen[:, None]).squeeze(-1)
        rows.extend({"question_id": bags[i]["uid"], "selected": c, "correct": int(h)}
                    for i, c, h in zip(indices, chosen.tolist(), hits.tolist()))
    return rows


def train(train_set, dev_set, seed, cell):
    torch.manual_seed(seed)
    model = ResidualFusion(cell)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, foreach=False)
    best_epoch, best_hits = 0, sum(r["correct"] for r in predict(model, dev_set))
    state = copy.deepcopy(model.state_dict())
    for epoch in range(1, 31):
        model.train()
        order = np.random.RandomState(seed + epoch * 1009).permutation(len(train_set))
        for start in range(0, len(order), 16):
            packed = batch(train_set, order[start:start+16])
            optimizer.zero_grad(set_to_none=True)
            loss = pair_loss(model(packed), packed[-1])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        hits = sum(r["correct"] for r in predict(model, dev_set))
        if hits > best_hits:
            best_epoch, best_hits = epoch, hits
            state = copy.deepcopy(model.state_dict())
    return state, best_epoch, best_hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--train", type=Path, required=True)
    fit.add_argument("--dev", type=Path, required=True)
    fit.add_argument("--cell", choices=("joint", "qwen_only", "granite_only"), default="joint")
    fit.add_argument("--seed", type=int, choices=range(4), required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--test", type=Path, required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    for cmd in (fit, evaluate):
        cmd.add_argument("--features", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.action == "train":
        sources = feature_sources(args.features)
        train_set, moments = bags_from(args.features, args.train)
        dev_set, _ = bags_from(args.features, args.dev, moments)
        train_ids = {b["uid"] for b in train_set}
        dev_ids = {b["uid"] for b in dev_set}
        if train_ids & dev_ids:
            raise ValueError("Training and validation question IDs overlap")
        state, epoch, hits = train(train_set, dev_set, args.seed, args.cell)
        model = dict(cell=args.cell, seed=args.seed, epoch=epoch, moments=moments, state=state,
                     fit_ids=sorted(train_ids | dev_ids), feature_sources=sources)
        publish(args.output, lambda f: torch.save(model, f))
        print(f"Selected epoch {epoch} with {hits}/{len(dev_set)} validation questions correct.")
    else:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved.get("feature_sources") and feature_sources(args.features) != saved["feature_sources"]:
            raise ValueError("Evaluation PRM snapshots or feature formats differ from training")
        test_set, _ = bags_from(args.features, args.test, saved["moments"])
        if set(saved["fit_ids"]) & {b["uid"] for b in test_set}:
            raise ValueError("Test IDs overlap training or validation")
        model = ResidualFusion(saved["cell"])
        model.load_state_dict(saved["state"], strict=True)
        outcomes = predict(model, test_set)
        publish(args.output, lambda f: f.write("".join(json.dumps(r) + "\n" for r in outcomes).encode()))
        print(f"Test accuracy: {sum(r['correct'] for r in outcomes) / len(outcomes):.4f}")


if __name__ == "__main__":
    main()
