"""Generate shared candidates and extract aligned per-step PRM features."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

import prm_runtime as runtime


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def file_id(question_id):
    return hashlib.sha256(question_id.encode()).hexdigest()


def pool_id(row):
    return hashlib.sha256(encoded([row["question_id"], row["problem"], row["candidates"]])).hexdigest()


def read_rows(path):
    if path.is_dir():
        for p in sorted(path.glob("*.json")):
            yield json.loads(p.read_text())
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def publish(path, writer):
    """Publish a complete file without overwriting a concurrent writer."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix=".partial-") as f:
        tmp = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def model_digest(snapshot):
    """Bind cached output to the contents of the tokenizer, config, and weights."""
    files = sorted(p for p in snapshot.iterdir() if p.is_file() and
                   p.suffix in {".json", ".jinja", ".txt", ".model", ".safetensors", ".bin"})
    if not files or not any(p.suffix in (".safetensors", ".bin") for p in files):
        raise ValueError("Expected a local snapshot containing model weights")
    digest = hashlib.sha256()
    for path in files:
        digest.update(encoded([path.name, path.stat().st_size]))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def validate_row(row, requires_candidates):
    for k in ("question_id", "problem"):
        if not isinstance(row[k], str) or not row[k].strip():
            raise ValueError(f"Expected nonempty {k}")
    if requires_candidates:
        candidates = row["candidates"]
        if not isinstance(candidates, list) or len(candidates) != 16:
            raise ValueError("The MATH protocol uses 16 candidates per question")
        for candidate in candidates:
            runtime.split_steps(candidate)
        if "pool_id" in row and row["pool_id"] != pool_id(row):
            raise ValueError("Stored pool ID differs from the candidate texts or ordering")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("generate", "score"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--model", required=True, type=Path, help="local Hugging Face snapshot")
        cmd.add_argument("--input", required=True, type=Path, nargs="+", help="one or more JSONL files or directories of single-question JSONs")
        cmd.add_argument("--output", required=True, type=Path, help="output directory (reuses complete matching records)")
        cmd.add_argument("--device", default="npu:0", help="e.g. npu:0, cuda:0, or cpu")
        if action == "generate":
            cmd.add_argument("--split", choices=("train", "dev", "test"), required=True)
        else:
            cmd.add_argument("--head", choices=tuple(runtime.HIDDEN_WIDTH), required=True)
    args = parser.parse_args()
    import numpy as np
    args.output.mkdir(exist_ok=True, parents=True)
    stamp = args.output / ".run"
    signature = {"format": 1, "action": args.action, "head": getattr(args, "head", None),
                 "split": getattr(args, "split", None), "device": args.device,
                 "weights_and_tokenizer_sha256": model_digest(args.model)}
    if stamp.exists():
        if json.loads(stamp.read_text()) != signature:
            parser.error("The model, device, split or feature format differs from this directory")
    else:
        if any(args.output.iterdir()):
            parser.error("The existing output directory has no model signature")
        publish(stamp, lambda f: f.write(encoded(signature)))
    seen = set()
    model, tokenizer = None, None
    for row in itertools.chain.from_iterable(read_rows(path) for path in args.input):
        validate_row(row, args.action == "score")
        uid = row["question_id"]
        if uid in seen:
            raise ValueError(f"Duplicate question_id: {uid}")
        seen.add(uid)
        key = file_id(uid)
        extension = ".json" if args.action == "generate" else ".npz"
        dest = args.output / (key + extension)
        if dest.exists():
            if args.action == "generate":
                previous = json.loads(dest.read_text())
                validate_row(previous, True)
                if (previous["question_id"], previous["problem"]) != (uid, row["problem"]):
                    raise ValueError(f"Previously generated question differs: {uid}")
            else:
                with np.load(dest, allow_pickle=False) as stored:
                    if str(stored["pool_id"]) != pool_id(row) or str(stored["question_id"]) != uid:
                        raise ValueError(f"Previously scored candidates differ: {uid}")
            continue
        if model is None:
            if args.action == "generate":
                model, tokenizer = runtime.load_generator(args.model, args.device)
            else:
                model, tokenizer = runtime.load_scorer(args.head, args.model, args.device)
        if args.action == "generate":
            seed = runtime.question_seed(args.split, uid)
            records = runtime.generate_question(model, tokenizer, row["problem"], seed)
            pool = {"question_id": uid, "problem": row["problem"], "candidates": [c["text"] for c in records]}
            pool["pool_id"] = pool_id(pool)
            publish(dest, lambda f: f.write(encoded(pool) + b"\n"))
        else:
            probabilities, hidden, offsets = [], [], [0]
            for text in row["candidates"]:
                scores, vectors = runtime.score_candidate(model, tokenizer, args.head, row["problem"], text)
                probabilities.append(scores)
                hidden.append(vectors)
                offsets.append(offsets[-1] + len(scores))
            arrays = dict(question_id=uid, pool_id=pool_id(row), head=args.head,
                          probabilities=np.concatenate(probabilities), hidden=np.concatenate(hidden),
                          offsets=np.asarray(offsets, dtype=np.int64))
            publish(dest, lambda f: np.savez(f, **arrays))
    if not seen:
        raise ValueError("Input contains no questions")
    print(f"{args.action}: {len(seen)} complete questions to {args.output}")


if __name__ == "__main__":
    main()
