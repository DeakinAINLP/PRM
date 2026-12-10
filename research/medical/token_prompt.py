"""Token-scoring prompt for the Confidence and Implicit channels."""

BON_SYSTEM_PROMPT = ("You are a medical reasoning expert. Solve the question by reasoning step "
                     "by step, then state your final answer clearly.")

BON_TRAJECTORY_PROMPT = """Solve the following medical question by reasoning step by step.

Format requirements:
- Use "Step 1:", "Step 2:", ... at the start of each reasoning step.
- Each step should be 1-3 sentences of clinical reasoning.
- Conclude with "The answer is X." where X is one option letter (A, B, C, D, or E).

Question: {question}
"""

def build_prompt(tok, full_question):
    """Render the chat prompt used to score continuation tokens under the two token-based heads."""
    msgs = [{"role": "system", "content": BON_SYSTEM_PROMPT},
            {"role": "user", "content": BON_TRAJECTORY_PROMPT.format(question=full_question)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
