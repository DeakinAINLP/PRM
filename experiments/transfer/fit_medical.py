"""Fit both Table 5 medical target networks from labeled Correctness/Progress features."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

import torch

from score_medical import aligned_candidates, load_source, paired_features

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research" / "medical"))
from fit_fusion import agg_logit_list, make_pack, std_stats, train_cell


SUBJECTS = ("anatomy", "clinical_knowledge", "college_biology", "college_medicine",
            "medical_genetics", "professional_medicine")


def training_split(dataset):
    """Keep the published pool order; MMLU feature caches also carry integer IDs."""
    path = Path(__file__).parent / "splits" / (dataset + ".csv")
    folds, aliases = {}, {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != "train":
                continue
            qid = row["question_id"]
            folds[qid] = int(row["fold"])
            aliases[qid] = qid
            if dataset == "mmlu":
                subject, split, index = qid.split("/")
                code = (SUBJECTS.index(subject) + 1) * 1000000
                code += (("dev", "validation").index(split) + 1) * 100000 + int(index)
                aliases[str(code)] = qid
    return folds, aliases


def training_bags(co_paths, pr_paths, folds, aliases, width):
    by_id = {}
    for key, co, pr in paired_features(co_paths, pr_paths):
        qid = aliases.get(str(key))
        if qid not in folds or qid in by_id:
            raise ValueError(f"unexpected or duplicate training question: {key}")
        ids, data = aligned_candidates(co, pr, width)
        if len(ids) != 32:
            raise ValueError(f"expected all 32 candidate slots for {qid}")
        labels = [co[i]["label"] for i in ids]
        if any(type(y) not in (int, bool) or y not in (0, 1) or y != pr[i]["label"]
               for i, y in zip(ids, labels)):
            raise ValueError(f"binary candidate outcomes must agree on both heads for {qid}")
        # Match the original order and float precision for native and step-level moments.
        za = [agg_logit_list(co[i]["step_scores"], "skip_last_mean") for i in ids]
        zb = [agg_logit_list(pr[i]["step_scores"], "min") for i in ids]
        by_id[qid] = {"qid": qid, "fold": folds[qid], "labels": labels, "zA": za, "zB": zb,
                      "tzA": torch.tensor(za), "tzB": torch.tensor(zb),
                      "la": [logs[:, 0] for logs, _, _ in data],
                      "lb": [logs[:, 1] for logs, _, _ in data],
                      "hcat": [hidden for _, _, hidden in data]}
    if set(by_id) != set(folds):
        raise ValueError(f"missing {len(set(folds) - set(by_id))} training questions")
    return [by_id[qid] for qid in folds]


def fit_once(train, valid, source_stats, width, seed, epochs=None):
    stats = source_stats if source_stats is not None else std_stats(train)
    mixed = [q for q in train if any(q["labels"]) and not all(q["labels"])]
    if not mixed:
        raise ValueError("the training fold contains no question with mixed outcomes")
    train_packs = make_pack(mixed, "step_free", stats, width)
    valid_packs = make_pack(valid, "step_free", stats, width) if valid else []
    model, _, best_epoch = train_cell("step_free", train_packs, valid_packs, stats, width,
                                      seed=seed, fixed_epochs=epochs)
    return model, stats, best_epoch


def fit_target(bags, source_stats, width, seed, out):
    if {q["fold"] for q in bags} != set(range(5)):
        raise ValueError("training requires all five assigned folds")
    if out.exists():
        raise FileExistsError(f"choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        result = Path(temp) / "target"
        for cell, fixed_stats in (("ST", source_stats), ("TT", None)):
            best_indices = []
            for fold in range(5):
                train = [q for q in bags if q["fold"] != fold]
                valid = [q for q in bags if q["fold"] == fold]
                _, _, index = fit_once(train, valid, fixed_stats, width, seed)
                best_indices.append(index)
            epochs = int(median(best_indices)) + 1
            model, stats, _ = fit_once(bags, [], fixed_stats, width, seed, epochs)
            dest = result / cell
            dest.mkdir(parents=True)
            torch.save(model.state_dict(), dest / "MODEL.pt")
            (dest / "STATS.json").write_text(json.dumps(stats, indent=2) + "\n")
            meta = {"cell": cell, "seed": seed, "fold_best_epoch_indices": best_indices,
                    "fixed_refit_epochs": epochs, "training_questions": len(bags)}
            (dest / "METADATA.json").write_text(json.dumps(meta, indent=2) + "\n")
        result.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["pubmedqa", "mmlu"])
    parser.add_argument("--correctness", required=True, type=Path, nargs="+", help="target training shards")
    parser.add_argument("--progress", required=True, type=Path, nargs="+", help="matching target training shards")
    parser.add_argument("--source", required=True, type=Path, help="MedQA cell_step_free.pt checkpoint")
    parser.add_argument("--seed", required=True, type=int, choices=range(4))
    parser.add_argument("--out", required=True, type=Path, help="new directory for this seed's ST and TT fits")
    args = parser.parse_args()
    torch.set_num_threads(2)
    source, width = load_source(args.source)
    if source.get("seed", args.seed) != args.seed:
        parser.error("select the MedQA source checkpoint for the requested seed")
    folds, aliases = training_split(args.dataset)
    bags = training_bags(args.correctness, args.progress, folds, aliases, width)
    fit_target(bags, source["stats"], width, args.seed, args.out)


if __name__ == "__main__":
    main()
