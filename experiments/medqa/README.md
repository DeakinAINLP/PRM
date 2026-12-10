# Fusion on MedQA

A frozen Llama-3.1-8B-Instruct policy sampled 32 reasoning trajectories per test question. All selectors saw the same candidates for the 1,273 questions in the five-option MedQA test split. A hit means the chosen trajectory's final answer matched the gold option. Accuracy is the fraction of questions with a hit.

From the repository root, run:

```sh
python3 experiments/medqa/reproduce.py
python3 experiments/medqa/step_average.py
```

The first command reconstructs the learned fusion grid, the three contributions to net gain and the question-disjoint experiment. It reads the recorded predictions, averages the four fusion seeds and prints Tables 3a, 3b and the values in Figure 3. Pass `--json` for the unrounded values. The second command starts earlier in the pipeline: it fits the score scales on the published training steps, fuses the two PRMs' test scores and selects a trajectory for each question. Both commands use the Python standard library.

## One question and the whole test set

On test question **114** (zero-based), Correctness picked candidate 28 and Progress picked candidate 7. Both were incorrect. The learned step-level Residual fuser selected a correct candidate in each of its four runs. Because the fuser scores all 32 trajectories, its winner can differ from both members' winners.

Across all 1,273 questions, Progress selected a correct trajectory on 70.7%. Learned step-level Residual fusion with Correctness reached 73.0% (four-seed mean). Relative to always following Progress, questions with exactly one correct member contributed +1.3 percentage points, questions with two incorrect members contributed +2.2, and questions with two correct members contributed −1.2. Each contribution uses **all test questions** as its denominator. Averaging standardized step scores with equal weights selected correctly on 918/1,273 questions (72.1%). [Figure 3](../../paper/fig3_gains_losses.pdf)

## Two experimental protocols

| | Original pairs (Table 3a) | Question-disjoint selection (Table 3b) |
|---|---|---|
| Fuser training | 1,117 questions with 12 candidate slots per question | 750 questions disjoint from the questions used to train the four PRMs |
| Choices | Five fixed pairs. Within each pair, cross-validation compared step and trajectory levels with Fixed weight, Gating and Residual. | Five-fold training cross-validation compared six pairs with two representations: standardized scores and within-question ranks. |
| Test | Each trained configuration scored the same 1,273 questions. Accuracy averages seeds 0–3. | The training-selected pair and representation were fixed before testing. Three-PRM averages and matched-capacity learned networks were evaluated in the same question-disjoint setting. |
| Baseline | Each pair's members as scored for fusion. | Members of the independently trained question-disjoint set. |

Pair codes are **Co** Correctness, **Pr** Progress, **Mp** MedPRM, **Ro** Rollout and **Lk** Likelihood. The MedPRM channel was trained using the released Med-PRM step labels. In the original grid, Fixed weight learns a coefficient shared by all inputs. Equal weights in Table 3b require no fuser training. Training folds in Table 3b selected **Co+Mp score averaging** (586/750 correct out of fold), which reached 70.8% on the test set.

## Files and units

All IDs are local to their split. Candidate IDs within each question are zero-based. Numeric exports contain model scores, predictions or evaluation records and do not require access to medical question text.

| File in `data/` | One row means | Fields |
|---|---|---|
| `copr_train_step_scores.jsonl.gz`, `copr_test_step_scores.jsonl.gz` | One question with ordered candidate slots | `question_id`, training `fold`, aligned `candidate_ids`, binary `correct`, and the two lists of per-candidate step probabilities `correctness_steps`, `progress_steps`. Each inner list follows reasoning order. Training retains the 12 original slots, including repeated candidate IDs when sampled more than once. Test records have 32 distinct slots. |
| `medprm_rollout_train.jsonl.gz`, `medprm_rollout_test.jsonl.gz` | The same questions and candidate slots as the Correctness + Progress files | Identical `question_id`, training `fold`, `candidate_ids`, and `correct`; the aligned step probability arrays are `medprm_steps` and `rollout_steps`. |
| `original_test.csv.gz` | One original (pair, seed, test question) | Member candidate IDs and hits in the order named by the pair; six binary fusion outcomes, one per level/operator. A `1` in a fusion column means the fuser selected a correct candidate. |
| `original_training_cv.csv` | One original (pair, seed) | Out-of-fold accuracy for each of the six configurations. The selected configuration maximizes the mean over seeds. |
| `disjoint_train_oof.csv.gz`, `disjoint_test.csv.gz` | One training or test question | Single-head hits and all 12 deterministic fusion hits. A suffix of `.score` or `.rank` specifies the representation. Training rows include the held-out fold. |
| `disjoint_matched_test.csv.gz` | One (test question, fuser seed) | Binary hits for learned one-, two- and three-head networks and deterministic three-head averages. The latter are repeated unchanged over seeds. |
| `test_groups.csv.gz` | One test question | Numerical group order for exact bootstrap replay and the additional three-head equal-step control. Each normalized test-question group contains one row. |
| `comparison_families.csv` | One prespecified Table 3b contrast | Compared systems, family size, difference and simultaneous 95% interval, all in percentage points. |
| `single_prm_metrics.csv` | One of the nine original PRMs | Full-precision Table 2 selection accuracy and conditional AUC from the nine-head score audit. These are aggregate reference values. |

`step_average.py` converts clipped step probabilities to logits and standardizes each PRM with the population mean and standard deviation of its training-slot logits (adding `1e-6` to the deviation). It averages the two standardized scores at every step. The trajectory score is the weighted mean of the fused step scores, with weights proportional to `exp(-score / 0.3)`. The highest-scoring candidate wins, with ties broken by candidate order. Learned hidden-state Residual predictions in the first command are recorded hits; the released probability arrays support score-based fusion.

## Statistical replay

With NumPy installed, reproduce the original Correctness + Progress gain over the stronger member (Progress). The fixed step-level Residual configuration reached **+2.298 percentage points**. Its unadjusted 95% interval is **[0.766, 3.888]**, displayed as [0.8, 3.9] in the paper. The bootstrap averages the four fusion seeds within each question before drawing 1,273 questions with replacement, 10,000 times (NumPy generator seed 0).

```sh
python3 experiments/medqa/bootstrap.py --headline-only
```

The full command also recomputes **54** adjusted paired-bootstrap intervals for the Table 3b pair-selection and matched-network experiments. It averages the four learned-seed outcomes per question first, uses 20,000 shared draws within each experiment, and checks the results against the original statistical output at full precision. The family sizes and each individual contrast appear in the accompanying CSV.

```sh
python3 experiments/medqa/bootstrap.py --output medqa_intervals.csv
```
