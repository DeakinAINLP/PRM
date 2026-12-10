"""Answer extraction and matching for multiple-choice reasoning."""

import re
from typing import Optional

def extract_answer(text: str) -> Optional[str]:
    """Extract the final answer from a reasoning chain.

    Handles multiple formats:
    - MedQA multiple choice: "The answer is E", "Answer: A", "选择E", "(E)"
    - Boxed: \\boxed{X}
    - Direct letter at end of reasoning
    """
    if not text:
        return None

    # Try boxed format
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        return boxed[-1].strip()

    # Try explicit answer patterns (most reliable)
    patterns = [
        r"(?:the answer is|the correct answer is|answer is)\s*[:\s]*\(?([A-E])\)?",
        r"(?:答案是|正确答案是|选择)\s*[:\s]*\(?([A-E])\)?",
        r"(?:Answer|ANSWER)\s*[:\s]*\(?([A-E])\)?",
        r"(?:Option|option)\s+([A-E])\b",
        r"\b([A-E])\s*(?:is the (?:correct|best) (?:answer|option|choice))",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    # Try standalone letter choice at end of text (common in MedQA)
    match = re.search(r"\b([A-E])\.\s*$", text.strip())
    if match:
        return match.group(1).upper()

    # Try parenthetical letter near end
    match = re.search(r"\(([A-E])\)\s*\.?\s*$", text.strip())
    if match:
        return match.group(1).upper()

    return None

def strict_option_match(prediction, ground_truth):
    """Score a MedQA candidate using the extracted five-option letter only."""
    if not isinstance(prediction, str) or not isinstance(ground_truth, str):
        return False
    gold = ground_truth.strip().upper()
    return gold in {"A", "B", "C", "D", "E"} and prediction.strip().upper() == gold

def exact_match(
    prediction: Optional[str],
    ground_truth: str,
    options: Optional[list] = None,
) -> bool:
    """Match a rollout/tree supervision target, allowing an option-text match.

    Handles:
    - Letter matching: "E" == "E"
    - Content matching: "Nitrofurantoin" → maps to option E → matches GT "E"
    - Case-insensitive
    """
    if not isinstance(prediction, str) or not prediction.strip() or not isinstance(ground_truth, str) or not ground_truth.strip():
        return False
    pred = prediction.strip().upper()
    gt = ground_truth.strip().upper()

    # Direct match
    if pred == gt:
        return True

    # If GT is a letter and options are provided, check if prediction matches option content
    if options and len(gt) == 1 and gt in "ABCDE":
        gt_index = ord(gt) - ord("A")
        if gt_index < len(options):
            gt_content = options[gt_index].strip().lower()
            if pred.lower() == gt_content or gt_content.startswith(pred.lower()):
                return True

    # If prediction is option content, try to find which letter it maps to
    if options and len(pred) > 1:
        for j, opt in enumerate(options):
            if opt.strip().lower() == pred.lower() or opt.strip().lower().startswith(pred.lower()):
                mapped_letter = chr(65 + j)
                if mapped_letter == gt:
                    return True

    return False
