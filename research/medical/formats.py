"""Input templates for prefix-only reward inference."""

from typing import List

EVAL_TOKEN = "[EVAL]"

def format_input_with_evidence(
    question: str,
    prefix: str,
    evidence: List[str],
) -> str:
    """Input for a verifier using retrieved evidence.

    Template: [Q] question [PREFIX] reasoning_steps [EVID] evidence [EVAL]
    """
    evidence_text = "\n".join(
        f"Document {i+1}: {doc}" for i, doc in enumerate(evidence)
    )
    return f"[Q] {question} [PREFIX] {prefix} [EVID] {evidence_text} {EVAL_TOKEN}"

def format_input_no_evidence(
    question: str,
    prefix: str,
) -> str:
    """Input for a verifier using only the question and reasoning prefix.

    Template: [Q] question [PREFIX] reasoning_steps [EVAL]
    """
    return f"[Q] {question} [PREFIX] {prefix} {EVAL_TOKEN}"

def build_vmc_prompt(full_question, prefix_full, suffix="The answer is"):
    """Evidence-free scoring prompt. prefix_full = '\\n'.join(steps[:t+1]) (the cumulative reasoning)."""
    if prefix_full:
        return f"{full_question}\n\nReasoning so far:\n{prefix_full}\n\n{suffix}"
    return f"{full_question}\n\n{suffix}"
