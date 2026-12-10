"""Sampling prompt and parsing rules for generated trajectories."""

import re
from typing import List
from answers import extract_answer as _extract_answer_first

_BON_ANS_PATTERNS = [
    r"(?:the answer is|the correct answer is|answer is)\s*[:\s]*\(?([A-E])\)?",
    r"(?:Answer|ANSWER)\s*[:\s]*\(?([A-E])\)?",
    r"(?:Option|option)\s+([A-E])\b",
    r"\b([A-E])\s*(?:is the (?:correct|best) (?:answer|option|choice))",
]

def extract_answer(text: str):
    """Last-match extraction for BoN trajectory output.

    Falls back to canonical extract_answer (first-match) if no late-match
    found, preserving compatibility with edge cases like \\boxed{X}.
    """
    if not text:
        return None
    for pattern in _BON_ANS_PATTERNS:
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        if matches:
            return matches[-1].group(1).upper()
    # Fallback: canonical extractor handles \\boxed{...} and end-of-text letters
    return _extract_answer_first(text)

BON_SYSTEM_PROMPT = (
    "You are a medical reasoning expert. Solve the question by reasoning step "
    "by step, then state your final answer clearly."
)

BON_TRAJECTORY_PROMPT = """Solve the following medical question by reasoning step by step.

Format requirements:
- Use "Step 1:", "Step 2:", ... at the start of each reasoning step.
- Each step should be 1-3 sentences of clinical reasoning.
- Conclude with "The answer is X." where X is one option letter (A, B, C, D, or E).

Question: {question}

Now provide your full step-by-step reasoning:"""

STEP_PATTERN = re.compile(r"(?:^|\n)\s*Step\s*\d+\s*[:\.]\s*", re.IGNORECASE)

def parse_trajectory(text: str) -> List[str]:
    """Split a generated trajectory into a list of step contents.

    Returns list of step bodies (without "Step N:" prefix). Final step
    typically contains "The answer is X."

    Blank text produces an empty list. A nonempty unnumbered response is one step.
    """
    if not text or not text.strip():
        return []
    # Split by "Step N:" boundary; first split[0] may be preamble
    parts = STEP_PATTERN.split(text)
    # Filter empty/whitespace-only parts
    steps = [p.strip() for p in parts if p.strip()]
    # If no "Step N:" markers found at all (parts==1), treat the whole text as 1 step
    if len(parts) == 1 and steps:
        return steps
    return steps

def build_cumulative_prefix(steps: List[str], up_to: int) -> str:
    """Return the cumulative reasoning prefix up to (and including) step `up_to`.

    Format mirrors training: step 1 bare; step 2+ prefixed with "Step N:".
    Index is 1-based: up_to=1 returns step 1 only, up_to=2 returns steps 1+2.
    """
    if up_to <= 0 or up_to > len(steps):
        up_to = len(steps)
    parts = []
    for i, s in enumerate(steps[:up_to]):
        if i == 0:
            parts.append(s)
        else:
            parts.append(f"Step {i+1}: {s}")
    return "\n".join(parts)
