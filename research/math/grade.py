"""Build aligned 16-candidate outcome manifests using the paper's PRM800K grader."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import signal
import sys

from prepare import encoded, file_id, pool_id, publish, read_rows, validate_row


def boxed_answer(text):
    """Read the final boxed or fbox command, including nested or escaped braces."""
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*", text))
    if not matches:
        return None
    start = matches[-1].end()
    if start == len(text) or text[start] != "{":
        return None
    depth, escaped = 1, False
    for pos in range(start + 1, len(text)):
        char = text[pos]
        if char == "\\":
            escaped = not escaped
            continue
        if not escaped:
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if not depth:
                    answer = text[start + 1:pos].strip()
                    return answer if 0 < len(answer) <= 4096 else None
        escaped = False
    return None


def load_verifier(root):
    hashes = {
        "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "grader.py": "9e8bbb6f504ee0d8068e1eca031d78174f1c925cfec391996fdf45c21bb016a9",
        "math_normalize.py": "13998bf8c35bdc8a76868c84e1704a78567e2552557fda69027cc186568d3a4d",
    }
    for name, expected in hashes.items():
        path = root / "grading" / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected the PRM800K revision documented in README.md: {name}")
    sys.path.insert(0, str(root.resolve()))
    from grading.grader import grade_answer
    return grade_answer


class GradingTimeout(BaseException):
    pass


def verify(answer, gold, grader):
    if answer is None or any(mark in answer for mark in ("__", "`", "\x00")):
        return 0

    def expired(signum, frame):
        raise GradingTimeout()

    old_handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 3)
    try:
        return int(grader(answer, gold))
    except (Exception, GradingTimeout):
        return 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def grade_split(pools, references, grader, output):
    # The reference manifest, rather than the order of hashed filenames, sets
    # the row order used by the seeded optimizer.
    seen = set()
    for ref in references:
        uid, gold = ref["question_id"], ref["answer"]
        if not isinstance(uid, str) or not uid or uid in seen:
            raise ValueError(f"Missing or duplicate reference question: {uid}")
        if not isinstance(gold, str) or not gold.strip():
            raise ValueError(f"Missing reference answer for {uid}")
        key = file_id(uid) + ".json"
        pool = json.loads((pools / key).read_text())
        validate_row(pool, True)
        if pool["question_id"] != uid:
            raise ValueError(f"Incorrect candidate pool for {uid}")
        seen.add(uid)
        hits = [verify(boxed_answer(text), gold, grader) for text in pool["candidates"]]
        output.write(encoded({"question_id": uid, "pool_id": pool_id(pool), "correct": hits}) + b"\n")
    if not seen or {file_id(q) + ".json" for q in seen} != {p.name for p in pools.glob("*.json")}:
        raise ValueError("Questions in the candidate directory and reference manifest differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", required=True, type=Path, help="output directory from prepare.py generate")
    parser.add_argument("--references", required=True, type=Path, help="ordered JSONL with question_id and answer")
    parser.add_argument("--grader-root", required=True, type=Path, help="directory containing the upstream grading package")
    parser.add_argument("--output", required=True, type=Path, help="new JSONL file for fit.py")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output file")
    grader = load_verifier(args.grader_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    publish(args.output, lambda f: grade_split(args.pools, read_rows(args.references), grader, f))


if __name__ == "__main__":
    main()
