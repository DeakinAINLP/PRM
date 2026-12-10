"""Render both teacher requests and the common student input for one reasoning step."""
import argparse
import json
from pathlib import Path
import random

RUBRIC = json.loads(Path(__file__).with_name("teacher_prompt.json").read_text())
EXAMPLE = {
    "question_options": "In a toy experiment, a counter begins at 3 and increases by 2. What does it display?\nA. 4\nB. 5\nC. 6",
    "steps": ["The initial count is 3.", "An increase calls for addition.", "Adding 2 gives 5."],
    "current_step": 2,
}


def render_views(question_options, steps, current_step):
    """Use a 1-based current-step index and already segmented trajectory steps."""
    if not isinstance(question_options, str) or not question_options.strip():
        raise ValueError("Expected a question with its answer options")
    if not isinstance(steps, list) or not steps or any(not isinstance(s, str) or not s.strip() for s in steps):
        raise ValueError("Expected nonempty reasoning steps in order")
    if type(current_step) is not int or not 1 <= current_step <= len(steps):
        raise ValueError("current_step is a 1-based step index")
    index = current_step - 1
    shared = {
        "question_options": question_options,
        "reasoning_before_current": steps[:index],
        "current_step": {"index": current_step, "text": steps[index]},
    }
    output = {}
    for arm, subsequent in (("prefix", []), ("full", steps[index+1:])):
        visible = dict(shared, subsequent_steps=subsequent)
        serialized = json.dumps(visible, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        output[arm] = {
            **RUBRIC["decoding"],
            "model": RUBRIC["model"],
            "messages": [
                {"role": "system", "content": RUBRIC["system"]},
                {"role": "user", "content": RUBRIC["instruction"] + "\nDATA:\n" + serialized},
            ],
        }
    prefix = "\n".join(steps[:current_step])
    output["student_input"] = f"{question_options}\n\nReasoning so far:\n{prefix}\n\nThe answer is"
    return output


def target_from_response(content):
    """Map the teacher's single JSON label to the student's fractional BCE target."""
    parsed = json.loads(content)
    if not isinstance(parsed, dict) or set(parsed) != {"label"} or parsed["label"] not in ("PROG", "NEUT", "REG"):
        raise ValueError('Expected exactly {"label": "PROG"}, {"label": "NEUT"} or {"label": "REG"}')
    return RUBRIC["label_targets"][parsed["label"]]


def epoch_order(rows, seed, epoch):
    if rows < 1 or seed not in (42, 43) or epoch not in (1, 2, 3):
        raise ValueError("Expected positive row count, seed 42 or 43, epoch 1–3")
    order = list(range(rows))
    random.Random(seed + epoch).shuffle(order)
    return order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="a JSON object with question_options, steps and current_step")
    parser.add_argument("--requests", action="store_true", help="print the complete two teacher requests")
    args = parser.parse_args()
    row = json.loads(args.input.read_text()) if args.input else EXAMPLE
    views = render_views(row["question_options"], row["steps"], row["current_step"])
    if args.requests:
        print(json.dumps(views, ensure_ascii=False, indent=2))
    else:
        for arm in ("prefix", "full"):
            body = views[arm]["messages"][1]["content"]
            visible = json.loads(body.split("\nDATA:\n", 1)[1])
            print(f"{arm} teacher: {json.dumps(visible, ensure_ascii=False)}")
        print("\nStudent input in both arms:\n" + views["student_input"])


if __name__ == "__main__":
    main()
