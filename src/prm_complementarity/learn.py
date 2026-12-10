"""Fit and apply a two-PRM fuser to aligned step probabilities and features."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

import torch
from torch import nn

from .data import aggregate, logit, number, read_questions


def last_token_features(last_hidden_state, attention_mask):
    """Extract the last unpadded token of each encoded reasoning prefix."""
    if last_hidden_state.ndim != 3 or last_hidden_state.shape[:2] != attention_mask.shape:
        raise ValueError("hidden states and the attention mask must align on batch and token axes")
    position = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    last = torch.where(attention_mask.bool(), position, -1).amax(dim=1)
    if (last < 0).any():
        raise ValueError("a reasoning prefix cannot be empty")
    return last_hidden_state[torch.arange(len(last), device=last.device), last]


def tensorize(questions, config):
    """Concatenate only within a candidate; scores for both PRMs share each step."""
    bags = []
    dimensions = None
    for row in questions:
        candidates = []
        for candidate in row["candidates"]:
            try:
                steps = candidate["steps"]
                if not isinstance(steps, list) or not steps:
                    raise ValueError("a candidate needs at least one aligned step")
                logs = [[logit(step["probabilities"][h]) for h in config["heads"]] for step in steps]
                native = [aggregate([s[i] for s in logs], agg) for i, agg in enumerate(config["aggregators"])]
                hidden = None
                if config["features"] == "hidden" and config["operator"] != "fixed":
                    vectors = []
                    for step in steps:
                        parts = [step["hidden"][h] for h in config["heads"]]
                        if not all(isinstance(v, list) and v for v in parts):
                            raise ValueError("each scorer needs a nonempty hidden vector")
                        widths = tuple(map(len, parts))
                        if dimensions is None:
                            dimensions = widths
                        if dimensions != widths:
                            raise ValueError("hidden dimensions changed between steps")
                        vectors.append([number(x) for part in parts for x in part])
                    hidden = torch.tensor(vectors, dtype=torch.float32)
                candidates.append((torch.tensor(logs, dtype=torch.float32),
                                   torch.tensor(native, dtype=torch.float32), hidden))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"question {row['question_id']!r}, candidate {candidate['candidate_id']!r}: {error}") from error
        bags.append({"row": row, "candidates": candidates})
    return bags, list(dimensions or [])


def moments(bags, level):
    matrices = [logs if level == "step" else native[None, :]
                for bag in bags for logs, native, _ in bag["candidates"]]
    scores = torch.cat(matrices, dim=0).double()
    return scores.mean(0).float(), (scores.std(0, unbiased=False) + 1e-6).float()


class Fuser(nn.Module):
    def __init__(self, config, widths):
        super().__init__()
        self.config = config
        if config["operator"] == "fixed":
            self.theta = nn.Parameter(torch.zeros(1))
        else:
            dim = sum(widths) if config["features"] == "hidden" else 3
            self.network = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 96), nn.ReLU(),
                                         nn.Dropout(0.3), nn.Linear(96, 1))
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)

    def candidate_score(self, candidate, stats):
        logs, native, hidden = candidate
        step_level = self.config["level"] == "step"
        values = logs if step_level else native[None, :]
        mean, sd = stats
        za, zb = ((values - mean) / sd).unbind(dim=1)
        if self.config["operator"] == "fixed":
            alpha = torch.sigmoid(self.theta)
            fused = alpha * za + (1 - alpha) * zb
        else:
            if self.config["features"] == "hidden":
                x = hidden if step_level else hidden.mean(0, keepdim=True)
            else:
                x = torch.stack([za, zb, za - zb], dim=1)
            correction = self.network(x).squeeze(-1).clamp(-5, 5)
            if self.config["operator"] == "gating":
                alpha = torch.sigmoid(correction)
                fused = alpha * za + (1 - alpha) * zb
            else:
                fused = (za + zb) / 2 + correction
        return (torch.softmax(-fused / 0.3, dim=0) * fused).sum() if step_level else fused[0]

    def forward(self, bag, stats):
        return torch.stack([self.candidate_score(c, stats) for c in bag["candidates"]])


def labels(bag):
    return [int(c["correct"]) for c in bag["row"]["candidates"]]


def margin_loss(values, outcomes):
    correct = torch.tensor(outcomes, dtype=torch.bool)
    best_correct = 0.5 * torch.logsumexp(values[correct] / 0.5, dim=0)
    best_wrong = 0.5 * torch.logsumexp(values[~correct] / 0.5, dim=0)
    return nn.functional.softplus(best_wrong - best_correct)


def train(config, widths, bags, epochs, seed, batch_size, validation=None):
    torch.manual_seed(seed)
    model = Fuser(config, widths)
    stats = moments(bags, config["level"])
    lr = 0.2 if config["operator"] == "fixed" else 0.003
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, foreach=False)
    best_accuracy, best_epoch = -1.0, 0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for start in range(0, len(bags), batch_size):
            batch = bags[start:start + batch_size]
            loss = torch.stack([margin_loss(model(bag, stats), labels(bag)) for bag in batch]).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss; check the input feature values")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if validation:
            model.eval()
            with torch.no_grad():
                hits = [labels(bag)[model(bag, stats).argmax().item()] for bag in validation]
            accuracy = sum(hits) / len(hits)
            if accuracy > best_accuracy:
                best_epoch, best_accuracy = epoch, accuracy
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= 6:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, stats, best_epoch, best_accuracy


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix="prm-fusion-", delete=False) as output:
        temp = Path(output.name)
    try:
        torch.save(checkpoint, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def fit(args):
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    if args.heads[0] == args.heads[1]:
        raise ValueError("select two different head names")
    if args.train.resolve() == args.model.resolve():
        raise ValueError("input data and checkpoint paths must differ")
    config = {"level": args.level, "operator": args.operator, "heads": args.heads,
              "aggregators": args.aggregators, "features": args.features}
    raw = read_questions(args.train)
    mixed = [q for q in raw if len({c["correct"] for c in q["candidates"]}) == 2]
    if not mixed:
        raise ValueError("training requires a question with both correct and wrong candidates")
    bags, widths = tensorize(mixed, config)
    epochs = args.epochs
    folds = []
    if args.cv:
        if any(type(q.get("fold")) is not int or q["fold"] not in range(5) for q in mixed):
            raise ValueError("--cv requires a fold integer 0..4 on each training question")
        for fold in range(5):
            train_bags = [b for b in bags if b["row"]["fold"] != fold]
            val_bags = [b for b in bags if b["row"]["fold"] == fold]
            if not train_bags or not val_bags:
                raise ValueError(f"empty validation or training partition for fold {fold}")
            _, _, best_epoch, accuracy = train(config, widths, train_bags, epochs, args.seed,
                                              args.batch_size, val_bags)
            folds.append({"fold": fold, "best_epoch": best_epoch, "accuracy": accuracy})
        epochs = int(median(f["best_epoch"] for f in folds))
    model, stats, _, _ = train(config, widths, bags, epochs, args.seed, args.batch_size)
    metadata = {"format_version": 1, "config": config, "hidden_dimensions": widths,
                "epochs": epochs, "seed": args.seed, "batch_questions": args.batch_size,
                "fit_questions": len(mixed), "fold_results": folds}
    save_checkpoint(args.model, {**metadata, "stats": list(stats), "state": model.state_dict()})
    print(json.dumps(metadata, indent=2))


@torch.no_grad()
def predict(args):
    payload = torch.load(args.model, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format")
    config, expected = payload["config"], payload["hidden_dimensions"]
    questions = read_questions(args.input, require_labels=False)
    bags, widths = tensorize(questions, config)
    if widths != expected:
        raise ValueError(f"checkpoint expects hidden dimensions {expected}, received {widths}")
    model = Fuser(config, widths)
    model.load_state_dict(payload["state"])
    model.eval()
    for bag in bags:
        row = bag["row"]
        scores = model(bag, payload["stats"])
        idx = scores.argmax().item()
        print(json.dumps({"question_id": row["question_id"],
                          "candidates": [{"candidate_id": c["candidate_id"], "fused_score": score}
                                         for c, score in zip(row["candidates"], scores.tolist())],
                          "selected_id": row["candidates"][idx]["candidate_id"]}, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("fit", help="fit one fuser on training questions")
    fit_parser.add_argument("train", type=Path)
    fit_parser.add_argument("--model", type=Path, required=True)
    fit_parser.add_argument("--heads", nargs=2, required=True)
    fit_parser.add_argument("--aggregators", nargs=2, choices=["min", "mean", "skip_last_mean"],
                            default=["skip_last_mean", "min"])
    fit_parser.add_argument("--operator", choices=["fixed", "gating", "residual"], required=True)
    fit_parser.add_argument("--level", choices=["step", "trajectory"], required=True)
    fit_parser.add_argument("--features", choices=["hidden", "scores"], default="hidden")
    fit_parser.add_argument("--epochs", type=int, default=30)
    fit_parser.add_argument("--seed", type=int, default=0)
    fit_parser.add_argument("--batch-size", type=int, default=16, help="questions per optimizer update")
    fit_parser.add_argument("--cv", action="store_true", help="choose refit duration by five-fold training CV")
    pred_parser = commands.add_parser("predict", help="score all candidates using a saved fuser")
    pred_parser.add_argument("input", type=Path)
    pred_parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "fit":
            fit(args)
        else:
            predict(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
