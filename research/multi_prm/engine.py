"""Fixed three slots, same network budget; absent slots use available information only."""
from dataclasses import dataclass, asdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HEADS = ("correctness", "progress", "medprm")


class ResidualMLP(nn.Module):
    """A shared 96-unit architecture for every ablation of the input heads."""
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, 96),
                                 nn.ReLU(), nn.Dropout(0.3), nn.Linear(96, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return torch.clamp(self.net(x), -5, 5).squeeze(-1)


def softmin(scores, mask, tau):
    weights = torch.softmax((-scores / tau).masked_fill(~mask, -float("inf")), dim=1)
    return (weights * scores.masked_fill(~mask, 0)).sum(1)


def question_loss(scores, labels):
    labels = torch.as_tensor(labels, device=scores.device)
    correct, wrong = scores[labels == 1], scores[labels == 0]
    return F.softplus(0.5 * torch.logsumexp(wrong / 0.5, 0)
                      - 0.5 * torch.logsumexp(correct / 0.5, 0))


@dataclass(frozen=True)
class Config:
    heads: tuple
    hdim: int = 4096
    tau: float = 0.3
    lr: float = 0.003

    def __post_init__(self):
        if self.hdim <= 0:
            raise ValueError("A positive hidden dimension is required")
        if not self.heads or len(set(self.heads)) != len(self.heads) or not set(self.heads) <= set(HEADS):
            raise ValueError("Choose distinct heads from correctness, progress and medprm")


class Fusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mlp = ResidualMLP(3 * config.hdim)

    def forward(self, pack):
        fused = pack["base"].clone()
        fused[pack["rows"], pack["cols"]] += self.mlp(pack["Xs"])
        return softmin(fused, pack["mask"], self.config.tau)


def validate(bags, config, training=False):
    seen = set()
    for bag in bags:
        if bag["qid"] in seen or (training and bag["namespace"] != "fusion_train"):
            raise ValueError("Duplicate or nontraining input")
        seen.add(bag["qid"])
        n = len(bag["traj_indices"])
        if n != 32 or len(set(bag["traj_indices"])) != 32:
            raise ValueError("Expected 32 distinct candidates for the matched experiment")
        if training and (len(bag["labels"]) != n or not set(bag["labels"]) <= {0, 1}):
            raise ValueError("Invalid outcomes")
        lengths = None
        for head in config.heads:
            if len(bag["steps"][head]) != n or len(bag["hidden"][head]) != n:
                raise ValueError("Missing candidate features")
            these = [t.numel() for t in bag["steps"][head]]
            if lengths is not None and lengths != these:
                raise ValueError("Head step alignment differs")
            lengths = these
            for score, hidden in zip(bag["steps"][head], bag["hidden"][head]):
                if not score.numel():
                    raise ValueError("Every trajectory must contain at least one step")
                if score.dtype != torch.float32 or hidden.dtype != torch.float32 or tuple(hidden.shape) != (score.numel(), config.hdim):
                    raise ValueError("Invalid score/hidden shape or dtype")
                if not torch.isfinite(score).all() or not torch.isfinite(hidden).all():
                    raise ValueError("Nonfinite score/hidden")


def standardization(bags, config):
    if not bags or any(b["namespace"] != "fusion_train" for b in bags):
        raise ValueError("Only training-side moments allowed")
    result = {}
    for head in config.heads:
        steps = np.concatenate([s.numpy() for b in bags for s in b["steps"][head]])
        result[head] = {"step": [float(steps.mean()), float(steps.std() + 1e-6)]}
    return result


def make_packs(bags, config, stats):
    packs = []
    for offset in range(0, len(bags), 16):
        chunk = bags[offset:offset + 16]
        spans, cursor = [], 0
        for b in chunk:
            spans.append((cursor, cursor + 32))
            cursor += 32
        step_lists = [[s for b in chunk for s in b["steps"][h]] for h in config.heads]
        width = max(s.numel() for s in step_lists[0])
        mask = torch.zeros((cursor, width), dtype=torch.bool)
        arrays = []
        for head, values in zip(config.heads, step_lists):
            array = torch.zeros((cursor, width))
            mean, std = stats[head]["step"]
            for i, s in enumerate(values):
                array[i, :s.numel()] = (s - mean) / std
                mask[i, :s.numel()] = True
            arrays.append(array)
        pack = {"bags": chunk, "spans": spans, "mask": mask,
                "base": torch.stack(arrays).mean(0)}
        pack["rows"], pack["cols"] = mask.nonzero(as_tuple=True)
        flat = {h: [s for b in chunk for s in b["hidden"][h]] for h in config.heads}
        features = []
        for i in range(cursor):
            present = {h: flat[h][i] for h in config.heads}
            fill = torch.stack(list(present.values())).mean(0)
            features.append(torch.cat([present[h] if h in present else fill for h in HEADS], -1))
        pack["Xs"] = torch.cat(features)
        packs.append(pack)
    return packs


def fit(bags, config, seed, epochs=30):
    torch.set_num_threads(2)
    validate(bags, config, training=True)
    stats = standardization(bags, config)
    mixed = [b for b in bags if any(b["labels"]) and not all(b["labels"])]
    if not mixed:
        raise ValueError("Training needs at least one question with both outcomes")
    packs = make_packs(mixed, config, stats)
    torch.manual_seed(seed)
    model = Fusion(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, foreach=False)
    for _ in range(epochs):
        model.train()
        for pack in packs:
            scores = model(pack)
            loss = torch.stack([question_loss(scores[a:b], q["labels"])
                                for (a, b), q in zip(pack["spans"], pack["bags"])]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite fusion loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite model")
    meta = {"config": asdict(config), "seed": seed, "epochs": epochs,
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_qids": [b["qid"] for b in bags],
            "training_group_keys": [b["group_key"] for b in bags],
            "fitting_qids": [b["qid"] for b in mixed],
            "optimizer": "Adam", "lr": config.lr, "foreach": False,
            "batch_questions": 16, "cpu_threads": 2}
    return model, stats, meta


def predict(model, bags, stats):
    validate(bags, model.config)
    output = []
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(bags), 16):
            for pack in make_packs(bags[offset:offset + 16], model.config, stats):
                scores = model(pack)
                for (a, b), bag in zip(pack["spans"], pack["bags"]):
                    s = scores[a:b]
                    if not torch.isfinite(s).all():
                        raise ValueError("Nonfinite prediction")
                    output.append({"namespace": bag["namespace"], "qid": bag["qid"],
                                   "group_key": bag["group_key"],
                                   "traj_idx": bag["traj_indices"][int(s.argmax())],
                                   "candidate_scores": s.tolist()})
    return output
