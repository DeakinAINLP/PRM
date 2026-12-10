"""Fit or apply a capacity-matched one-, two-, or three-PRM residual network."""
import argparse
import gzip
import json
import math
from pathlib import Path

import torch

from engine import HEADS, Config, Fusion, fit, predict


def read_features(manifest, heads, training):
    """Load aligned per-question tensors. Only requested heads are read into the model."""
    opener = gzip.open if manifest.suffix == ".gz" else open
    with opener(manifest, "rt", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    bags = []
    for record in records:
        group = record["group_id"]
        if not isinstance(group, str) or not group:
            raise ValueError("group_id must be a nonempty string stable across data splits")
        feature_path = manifest.parent / record["features"]
        item = torch.load(feature_path, map_location="cpu", weights_only=True)
        ids = item["candidate_ids"]
        if not isinstance(ids, list) or any(type(i) is not int for i in ids):
            raise ValueError("candidate_ids must be a list of integer trajectory IDs")
        if len(ids) != 32 or ids != sorted(set(ids)):
            raise ValueError("Expected 32 distinct candidate IDs in ascending order")
        if item["question_id"] != record["question_id"]:
            raise ValueError("Feature file and manifest disagree on the question ID")
        steps, hidden = {}, {}
        for h in heads:
            probs = item["probabilities"][h]
            steps[h] = []
            for traj in probs:
                values = traj.tolist() if isinstance(traj, torch.Tensor) else traj
                if not values or any(isinstance(x, bool) or not 0 <= x <= 1 for x in values):
                    raise ValueError("Expected finite step probabilities in [0, 1]")
                clipped = [min(1-1e-6, max(1e-6, float(x))) for x in values]
                logits = [math.log(x) - math.log1p(-x) for x in clipped]
                steps[h].append(torch.tensor(logits, dtype=torch.float32))
            hidden[h] = [value.float() for value in item["hidden"][h]]
        bag = {"qid": record["question_id"], "group_key": group, "traj_indices": ids,
               "namespace": "fusion_train" if training else "evaluation", "steps": steps,
               "hidden": hidden, "labels": []}
        if training:
            bag["fold"] = record["fold"]
            bag["labels"] = item["correct"]
            if type(bag["fold"]) is not int or bag["fold"] not in range(5):
                raise ValueError("Training folds must be 0–4")
            if (not isinstance(bag["labels"], list) or len(bag["labels"]) != len(ids)
                    or any(type(x) not in (bool, int) or x not in (0, 1) for x in bag["labels"])):
                raise ValueError("Training outcomes must be a binary list aligned to candidate_ids")
        bags.append(bag)
    if not bags or len({b["qid"] for b in bags}) != len(bags):
        raise ValueError("Manifest must contain unique questions")
    if training:
        folds = {}
        for b in bags:
            if folds.setdefault(b["group_key"], b["fold"]) != b["fold"]:
                raise ValueError("A question group appears in multiple folds")
    return bags


def write_predictions(records, path):
    with path.open("x", encoding="utf-8") as f:
        for row in records:
            record = {"question_id": row["qid"], "candidate_id": row["traj_idx"],
                      "scores_in_candidate_order": row["candidate_scores"]}
            f.write(json.dumps(record, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("fit", help="fit on training groups; optionally hold out a fold")
    train.add_argument("--train", type=Path, required=True)
    train.add_argument("--heads", nargs="+", choices=HEADS, required=True)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--hold-out-fold", type=int, choices=range(5))
    train.add_argument("--oof-predictions", type=Path)
    test = commands.add_parser("predict", help="score an independent evaluation pool")
    test.add_argument("--input", type=Path, required=True)
    test.add_argument("--model", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outputs = ([args.model, args.oof_predictions] if args.action == "fit" else [args.output])
    outputs = [p for p in outputs if p is not None]
    if len({p.resolve() for p in outputs}) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("Each output needs its own unused path")
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "fit":
        if args.epochs < 1 or len(set(args.heads)) != len(args.heads):
            parser.error("Use positive epochs and distinct PRMs")
        if (args.hold_out_fold is None) != (args.oof_predictions is None):
            parser.error("--hold-out-fold and --oof-predictions must be supplied together")
        heads = tuple(h for h in HEADS if h in args.heads)
        data = read_features(args.train, heads, training=True)
        fit_data = [q for q in data if q["fold"] != args.hold_out_fold]
        held_data = [q for q in data if q["fold"] == args.hold_out_fold]
        if not fit_data or (args.hold_out_fold is not None and not held_data):
            parser.error("Training and each requested validation fold must contain questions")
        dimension = fit_data[0]["hidden"][heads[0]][0].shape[-1]
        config = Config(heads, dimension)
        model, stats, meta = fit(fit_data, config, args.seed, epochs=args.epochs)
        if held_data:
            write_predictions(predict(model, held_data, stats), args.oof_predictions)
        with args.model.open("xb") as f:
            torch.save({"config": meta["config"], "statistics": stats, "weights": model.state_dict(),
                        "training_groups": sorted(set(meta["training_group_keys"])),
                        "seed": args.seed, "epochs": args.epochs}, f)
        print(f"Fitted {meta['parameters']:,} parameters on {len(fit_data)} training questions.")
    else:
        saved = torch.load(args.model, map_location="cpu", weights_only=True)
        config = Config(**saved["config"])
        model = Fusion(config)
        model.load_state_dict(saved["weights"])
        bags = read_features(args.input, config.heads, training=False)
        if set(saved["training_groups"]) & {bag["group_key"] for bag in bags}:
            raise ValueError("Evaluation includes a training question group")
        write_predictions(predict(model, bags, saved["statistics"]), args.output)


if __name__ == "__main__":
    main()
