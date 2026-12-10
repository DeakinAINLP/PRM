"""Score all four medical transfer conditions with one seed's fitted checkpoints."""
import argparse
import json
from pathlib import Path

import torch

from prm_complementarity.data import logit
from prm_complementarity.learn import Fuser


CONFIG = {"operator": "residual", "level": "step", "features": "hidden"}


def read_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def residual(state, width):
    model = Fuser(CONFIG, [width, width])
    prefix = "mlp.net."
    if not all(key.startswith(prefix) for key in state):
        raise ValueError("expected the medical Residual fuser state dictionary")
    model.network.load_state_dict({key[len(prefix):]: value for key, value in state.items()})
    return model.eval()


def moments(stats):
    values = torch.tensor([stats["la"], stats["lb"]], dtype=torch.float32)
    if values.shape != (2, 2) or not values.isfinite().all() or (values[:, 1] <= 0).any():
        raise ValueError("each PRM needs a finite mean and a positive training scale")
    return values[:, 0], values[:, 1]


def load_source(source_path):
    source = read_pt(source_path)
    if (source["kind"], source["agg_a"], source["agg_b"], source["tau"]) != (
            "step_free", "skip_last_mean", "min", 0.3):
        raise ValueError("expected the Correctness–Progress step-level Residual source checkpoint")
    width = source["state"]["mlp.net.0.weight"].numel() // 2
    return source, width


def load_conditions(source_path, st_dir, tt_dir):
    source, width = load_source(source_path)
    source_model = residual(source["state"], width)
    source_stats = moments(source["stats"])
    conditions = {"source_fuser": (source_model, source_stats)}
    seed = source.get("seed")
    for cell, name, path in (("ST", "target_weights", st_dir), ("TT", "target_fuser", tt_dir)):
        meta = json.loads((path / "METADATA.json").read_text())
        if meta["cell"] != cell or meta["fixed_refit_epochs"] is None:
            raise ValueError(f"{path}: expected a full target refit for {cell}")
        if seed is not None and seed != meta["seed"]:
            raise ValueError("the supplied checkpoints must refer to the same fusion seed")
        seed = meta["seed"]
        stats = moments(json.loads((path / "STATS.json").read_text()))
        if cell == "ST" and not all(torch.equal(a, b) for a, b in zip(stats, source_stats)):
            raise ValueError("the ST checkpoint must use the MedQA training moments")
        conditions[name] = (residual(read_pt(path / "MODEL.pt"), width), stats)
    conditions["target_scale"] = source_model, conditions["target_fuser"][1]
    return conditions, width


def aligned_candidates(co, pr, width):
    if not co or co.keys() != pr.keys():
        raise ValueError("both PRMs must score the same nonempty candidate pool")
    candidates = []
    ids = list(co)
    for cid in ids:
        a, b = co[cid], pr[cid]
        n = len(a["step_scores"])
        if not n or len(b["step_scores"]) != n:
            raise ValueError(f"step counts disagree or are empty for candidate {cid}")
        logs = torch.tensor([[logit(float(x)), logit(float(y))]
                             for x, y in zip(a["step_scores"], b["step_scores"])], dtype=torch.float32)
        vectors = [row["hiddens"] for row in (a, b)]
        if any(h.shape != (n, width) or not h.is_floating_point() or not h.isfinite().all()
               for h in vectors):
            raise ValueError(f"invalid hidden vectors for candidate {cid}")
        candidates.append((logs, None, torch.cat(vectors, dim=1).float()))
    return ids, candidates


@torch.no_grad()
def score_question(co, pr, conditions, width):
    """The first candidate in the saved pool order wins a tie."""
    ids, candidates = aligned_candidates(co, pr, width)
    output = {}
    for name, (model, stats) in conditions.items():
        scores = model({"candidates": candidates}, stats)
        if not scores.isfinite().all():
            raise ValueError(f"nonfinite scores in {name}")
        output[name] = {"scores": scores.tolist(), "selected_id": ids[scores.argmax().item()]}
    return {"candidate_ids": ids, "conditions": output}


def paired_features(co_paths, pr_paths):
    if len(co_paths) != len(pr_paths):
        raise ValueError("supply one matching Progress shard per Correctness shard")
    seen = set()
    for co_path, pr_path in zip(co_paths, pr_paths):
        co, pr = read_pt(co_path), read_pt(pr_path)
        if not co or co.keys() != pr.keys() or seen.intersection(co):
            raise ValueError(f"{co_path}, {pr_path}: missing, mismatched or repeated questions")
        seen.update(co)
        for qid in co:
            yield qid, co[qid]["trajs"], pr[qid]["trajs"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correctness", type=Path, nargs="+", required=True, help="ordered feature shards")
    parser.add_argument("--progress", type=Path, nargs="+", required=True, help="matching feature shards")
    parser.add_argument("--source", type=Path, required=True, help="MedQA cell_step_free.pt checkpoint")
    parser.add_argument("--st", type=Path, required=True, help="target refit directory, source scaling")
    parser.add_argument("--tt", type=Path, required=True, help="target refit directory, target scaling")
    args = parser.parse_args()
    conditions, width = load_conditions(args.source, args.st, args.tt)
    for qid, co, pr in paired_features(args.correctness, args.progress):
        row = score_question(co, pr, conditions, width)
        print(json.dumps({"question_id": qid, **row}, allow_nan=False))


if __name__ == "__main__":
    main()
