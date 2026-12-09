# What changes when the labeling teacher can read later steps?

Figure 2b (right) tests one design choice while keeping the student PRM fixed. For the **same current step**, the prefix teacher saw the question, answer options and reasoning through that step. The full-view teacher also saw the actual subsequent steps in that candidate. Both requests used the same teacher, instructions and decoding. The continuation is the model's attempted solution and can itself be wrong. Neither teacher received the gold answer, an outcome flag, or retrieved documents.

## Inspect one matched pair

From the repository root:

```sh
python3 research/teacher_scope/paired_views.py
python3 research/teacher_scope/paired_views.py --requests
python3 research/teacher_scope/test_paired_views.py
```

The example uses an invented arithmetic problem so the information boundary is easy to see. Its second step says that an increase calls for addition. The prefix teacher sees through that step. The full-view teacher also sees the next step carrying out the addition. Both students see exactly the same question and reasoning through step two. At the final step, the two teacher requests are identical because there is no subsequent step to reveal.

To inspect your own trajectory, pass `--input example.json` with a `question_options` string (question and formatted options), an ordered list of `steps`, and a 1-based `current_step` index. The program renders requests locally. The [complete teacher rubric](teacher_prompt.json) specifies DeepSeek-v4-flash-0731, temperature 0, a 16,384-token completion limit and the three labels. Each request asks for one JSON label on the current step. It maps to a soft target of 1 for progress (`PROG`), 0.5 for neutral (`NEUT`), or 0 for regress (`REG`).

## Paired student training

| Setting | Value shared across arms |
|---|---|
| Model and initialization | Llama-3.1-8B-Instruct with a fresh LoRA adapter and a 4,096→256→1 ReLU/sigmoid reward head. Within each seed the two arms started from the same parameter values. |
| Inputs | Same question/options, same reasoning prefix through the scored step, same text suffix and token IDs. Input length limit 1,280 tokens. |
| Examples | 16,000 matched step rows per arm, plus 400 held-out rows for label fidelity. Repeat teacher requests were excluded from student training. |
| Schedule | Seeds 42 and 43. Three passes over the same rows per model, 500 updates per pass. The two arms shared each epoch's permutation and matched random-number states. |
| Optimization | Fractional binary cross-entropy, AdamW at 0.0002, weight decay 0.01, 75 warm-up updates then linear decay. Microbatch 4, accumulation 8, gradient norm clipped at 1.0. LoRA rank 16, alpha 32, dropout 0.05 on the four attention and three MLP projections. |
| Evaluation checkpoint | Final update 1,500 for each of the four students. |

The two arms differed in the **source of the target value** for each step. The student input in both arms ends with `The answer is`; the student receives no subsequent steps. `epoch_order` implements the matched row-order rule. The training table above describes the original runs. This example exposes the paired input construction and the figure's [numerical replay](../../experiments/design_controls/README.md), including the question-group bootstrap.

## Read the right panel of Figure 2b

Each student ranks the same 32 candidates on each of 1,273 MedQA test questions. On average, when the teacher could see later steps, the student's within-question rank correlation with MedPRM rose from 0.346 to 0.358, and its correlation with Correctness fell from 0.310 to 0.291. The change in the gap between those two correlations was 0.0309 (adjusted 95% interval [0.0190, 0.0427]). This tests how the teacher's view changes the reward signal learned by a student that can still see only a prefix.
