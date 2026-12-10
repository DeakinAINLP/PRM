"""Command-line analysis of candidate-level scores."""
import argparse
import json
import sys
from pathlib import Path

from .data import read_questions
from .metrics import compare, fit_scale


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("compare", help="compare two PRMs on the same candidates")
    run.add_argument("input", type=Path)
    run.add_argument("--heads", nargs=2, required=True, metavar=("A", "B"))
    run.add_argument("--method", choices=["rank", "score"], default="rank")
    run.add_argument("--train", type=Path, help="disjoint calibration questions for score averaging")
    run.add_argument("--picks", type=Path, help="write per-question selections as JSON lines")
    args = parser.parse_args(argv)

    if (args.method == "score") != bool(args.train):
        parser.error("--method score requires --train; rank averaging uses no calibration file")
    if args.picks and args.picks.resolve() in {p.resolve() for p in (args.input, args.train) if p}:
        parser.error("the picks destination must differ from the input files")
    try:
        questions = read_questions(args.input)
        scale = None
        if args.train:
            train = read_questions(args.train, require_labels=False)
            if {q["question_id"] for q in train} & {q["question_id"] for q in questions}:
                raise ValueError("the evaluation and calibration question IDs overlap")
            scale = fit_scale(train, args.heads)
        summary, selections = compare(questions, args.heads, scale)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.picks:
        with args.picks.open("w", encoding="utf-8") as output:
            for row in selections:
                print(json.dumps(row), file=output)
    print(json.dumps(summary, indent=2, allow_nan=False))


def compare_main():
    """Installed prm-compare also accepts the original explicit subcommand."""
    args = sys.argv[1:]
    main(args if args[:1] == ["compare"] else ["compare", *args])


if __name__ == "__main__":
    main()
