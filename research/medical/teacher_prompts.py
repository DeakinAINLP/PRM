"""Templates used to label correctness, progress and generative critiques. Gold-answer and evidence access are set explicitly."""

_STEP_SYS = {
    "correctness": (
        "You are a medical reasoning verifier. Given the question, options, retrieved evidence, the "
        "reasoning so far, and THE CURRENT STEP, score whether the CURRENT STEP is factually/medically "
        "CORRECT (use established medical knowledge; the retrieved evidence is supporting context, not the "
        "sole criterion). Judge ONLY this step's local correctness — do NOT reward it for moving toward any "
        "answer, and do NOT penalize a correct step just because the overall path may fail. Use this scale: "
        "0.90-1.00 = CORRECT (accurate, consistent with knowledge/evidence, no error); "
        "0.70-0.89 = MOSTLY CORRECT (correct but a minor imprecision/incompleteness or only indirect support); "
        "0.40-0.60 = NEUTRAL/UNVERIFIABLE (restatement, setup, or no checkable factual claim); "
        "0.20-0.39 = FLAWED (an inaccurate or unsupported claim, but not decisive); "
        "0.00-0.19 = WRONG (factually incorrect, or directly contradicts established knowledge/evidence)."
    ),
    "attribution": (
        "You are a medical evidence-attribution verifier. Given the question, options, retrieved "
        "evidence, the reasoning so far, and THE CURRENT STEP, judge ONLY whether the CURRENT STEP's "
        "claim is SUPPORTED BY / DERIVABLE FROM the retrieved evidence. Score 1.0 if the step's "
        "assertion is directly stated in or logically entailed by the evidence — EVEN IF it does not "
        "advance toward any answer, EVEN IF this reasoning path later turns out to be wrong. Score 0.0 "
        "if the step's assertion is NOT supported by (or contradicts) the evidence — EVEN IF the "
        "assertion happens to be true, or lies on the path to the correct answer. Do NOT reward or "
        "penalize factual correctness, decisiveness, or movement toward any answer; judge ONLY "
        "evidence-support."
    ),
    "reachability": (
        "You are a medical reasoning value estimator. Given the question, options, retrieved evidence, "
        "the reasoning so far, and THE CURRENT STEP, judge whether THIS STEP keeps the trajectory ON "
        "TRACK to reach the correct answer. Score 1.0 if it advances toward the correct answer, 0.0 if "
        "it derails / makes reaching the correct answer unlikely."
    ),
}

_STEP_USER = """Question: {question}

Options:
{options}
{gold_line}{evidence_block}Reasoning so far:
{prefix}

CURRENT STEP to judge:
{step_text}

Output JSON {{"score": <float 0-1>}}."""

_WHOLE_SYS = ("You are a careful medical reasoning auditor. Follow the labeling instructions exactly "
              "and respond in the requested per-step format.")

_WHOLE_USER_CORRECTNESS = """You are auditing the reasoning of an attempt to answer a medical multiple-choice question.
You are given the question, the retrieved evidence, and the reasoning broken into numbered steps.
Label EACH step. Be STRICT about what counts as an error — most of this reasoning is actually SOUND.

  REG  = a DECISIVE mistake that, on its own, makes the final answer WRONG: a clear factual/logical error,
         or a misread of the evidence that changes the conclusion. REG is RARE.
         Do NOT mark REG for: a minor imprecision, an incomplete explanation, a stylistic issue, a
         debatable-but-defensible claim, or a step that is merely "not the strongest phrasing".
         If you are not CONFIDENT a step is a decisive answer-changing error → it is NOT REG.
  PROG = a correct, evidence-supported inference that genuinely advances toward the right answer.
  NEUT = restatement/setup, or anything you are not confident is a decisive error.

IMPORTANT: a fully correct line of reasoning should have ZERO REG steps. Do NOT invent flaws to fill a quota.

QUESTION + OPTIONS:
{Q}
{gold_block}
EVIDENCE:
{EV}

REASONING STEPS:
{STEPS}

Name the SINGLE critical error step ONLY if you are confident a step contains a DECISIVE, answer-changing
error; otherwise "none".

Respond EXACTLY in this format (one line per step, then the critical line):
Step 1: <PROG|NEUT|REG>
...
Step {N}: <PROG|NEUT|REG>
Critical error: <Step k | none>"""

_WHOLE_USER_REACHABILITY = """You are auditing whether a reasoning attempt is ON TRACK to reach the correct answer of a medical multiple-choice question.
You are given the question, the retrieved evidence{gt_clause}, and the reasoning broken into numbered steps.
Label EACH step by its effect on REACHING the correct answer:

  REG  = the step DERAILS the trajectory: it makes reaching the correct answer substantially less likely
         (a wrong turn or a decisive error).
  PROG = the step ADVANCES the trajectory toward the correct answer (a useful, on-track inference).
  NEUT = setup/restatement, or a step that neither clearly advances nor derails.

QUESTION + OPTIONS:
{Q}
{gold_block}
EVIDENCE:
{EV}

REASONING STEPS:
{STEPS}

Respond EXACTLY in this format (one line per step):
Step 1: <PROG|NEUT|REG>
...
Step {N}: <PROG|NEUT|REG>"""

def _fmt_options(options):
    if isinstance(options, dict):
        return "\n".join(f"{k}: {v}" for k, v in options.items())
    if isinstance(options, (list, tuple)):
        return "\n".join(f"{chr(65 + i)}: {o}" for i, o in enumerate(options))
    return str(options)

def _fmt_evidence(evidence):
    if isinstance(evidence, (list, tuple)):
        return "\n".join(f"Document {i + 1}: {d}" for i, d in enumerate(evidence))
    return str(evidence)

def _build_q(row):
    return row.get("question", "") + "\n\nOptions:\n" + _fmt_options(row.get("options", []))

def build_stepwise(row, args):
    sys_p = _STEP_SYS[args.question]
    sys_p += "" if args.gt == "on" else " The correct answer is withheld."
    sys_p += ' Output JSON {"score": <float>}.'
    gold_line = f"Correct answer: {row.get('gold_answer', '')}\n\n" if args.gt == "on" else ""
    ev_block = (f"Retrieved evidence:\n{_fmt_evidence(row.get('evidence', []))}\n\n"
                if args.evidence == "on" else "")
    user = _STEP_USER.format(
        question=row.get("question", ""), options=_fmt_options(row.get("options", [])),
        gold_line=gold_line, evidence_block=ev_block,
        prefix=row.get("prefix", ""), step_text=row.get("step_text", ""),
    )
    return sys_p, user

def build_whole(traj_meta, steps, args):
    Q = _build_q(traj_meta)
    EV = _fmt_evidence(traj_meta.get("evidence", [])) if args.evidence == "on" else "(none provided)"
    steps_str = "\n".join(f"Step {i + 1}: {s[:args.max_chars_step]}" for i, s in enumerate(steps))
    gold = traj_meta.get("gold_answer", "")
    if args.question == "correctness":
        gold_block = f"\nCorrect answer: {gold}\n" if args.gt == "on" else ""
        user = _WHOLE_USER_CORRECTNESS.format(Q=Q, gold_block=gold_block, EV=EV,
                                              STEPS=steps_str, N=len(steps))
    else:  # reachability
        gt_clause = ", the correct answer," if args.gt == "on" else ""
        gold_block = f"\nCorrect answer: {gold}\n" if args.gt == "on" else ""
        user = _WHOLE_USER_REACHABILITY.format(Q=Q, gt_clause=gt_clause, gold_block=gold_block,
                                               EV=EV, STEPS=steps_str, N=len(steps))
    return _WHOLE_SYS, user

SYS = ("You are a careful medical reasoning auditor. For each numbered reasoning step you write a short "
       "critique and a Yes/No verdict, following the requested format exactly.")

USER_TMPL = """You are auditing an attempt to answer a medical multiple-choice question. You are given the
question, the options, and the reasoning broken into numbered steps. The correct answer is NOT given.

For EACH step decide whether it is a correct, on-track inference. Be STRICT about what counts as wrong:
most steps are sound. Say "No" ONLY if the step makes a DECISIVE, answer-changing error (a clear
factual or logical mistake). A restatement, setup, minor imprecision, or defensible claim is "Yes".

QUESTION + OPTIONS:
{Q}

REASONING STEPS:
{STEPS}

Respond EXACTLY in this format — two lines per step, the critique ONE short sentence:
Step 1: <critique>
Verdict 1: <Yes|No>
...
Step {N}: <critique>
Verdict {N}: <Yes|No>"""
