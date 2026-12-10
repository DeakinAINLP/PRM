# Analyze and fuse two process reward models

A candidate is a complete reasoning trajectory. Each PRM scores the same candidates, and the highest-scoring candidate supplies its answer. Run the commands from the repository root in the same shell. The comparison tool uses Python 3.9 or later and its standard library.

## A real MedQA question

Correctness and Progress disagree on MedQA test question 114. These commands extract their recorded step probabilities for the same 32 candidates, compute each PRM’s trajectory scores for the fusion comparison, and print all three selections.

```bash
export PYTHONPATH=src
python3 examples/export_medqa.py --split test --question 114 > q114.jsonl
python3 -m prm_complementarity compare q114.jsonl --heads Correctness Progress --picks picks.jsonl
cat picks.jsonl
```

```json
{"question_id":"medqa-test-114","member_picks":{"Correctness":28,"Progress":7},"fusion_pick":6}
```

Correctness prefers candidate 28 and Progress prefers candidate 7. Both candidates have a wrong answer. Equal averaging of the within-question ranks selects candidate 6, which has a correct answer. This example illustrates how combining the scores across **all candidates** can recover a solution that neither PRM selected. For the effect over all 1,273 questions and the learned fuser in the paper, see the [MedQA experiments](../experiments/medqa/).

## Bring candidate scores

Use one JSON object per line for each question. Candidate IDs must be unique within the question. Keep candidate order fixed across methods. Here is one candidate pool from the illustrative three-question file.

```json
{"question_id":"example-1","candidates":[{"candidate_id":"u","correct":0,"scores":{"A":4,"B":1}},{"candidate_id":"v","correct":0,"scores":{"A":1,"B":4}},{"candidate_id":"w","correct":1,"scores":{"A":3,"B":3}},{"candidate_id":"x","correct":0,"scores":{"A":2,"B":2}}]}
```

For **rank averaging**, the tool takes the midrank of each candidate under each PRM, rescales ranks to [−1, 1] within the question, then averages the two values. For **score averaging**, each PRM is standardized with its mean and population standard deviation over all candidate slots in a separate calibration set. The denominator includes the paper's numerical offset of 10⁻⁶. The first candidate in file order wins a tie for the maximum. The example files contain synthetic scores for exercising the interface.

```bash
python3 -m prm_complementarity compare examples/scores.jsonl --heads A B
python3 -m prm_complementarity compare examples/scores.jsonl --heads A B \
  --method score --train examples/calibration.jsonl
```

* `member_accuracy` and `fusion_accuracy` give the fraction of questions on which the selected candidate is correct. `candidate_pool_oracle` is the fraction with any correct candidate in the pool.
* `mean_spearman` measures similarity between the two rankings. The tool computes a correlation for each question and averages across questions with nonconstant rankings. `conditional_auc` gives each PRM's chance of ranking a correct candidate above an incorrect one, averaged over questions containing both outcomes. A tied correct–incorrect pair earns half credit.
* `headroom_pp` is the percentage of questions on which the stronger PRM selects a wrong candidate and its partner selects a correct one. Strength is determined by single-PRM selection accuracy across all evaluated questions. If tied, the first named head is the reference.
* `change_by_group_pp` splits the gain over that reference across questions where only one, neither or both PRMs selected correctly. Each contribution uses **all questions** as its denominator. Their sum equals `gain_over_stronger_pp`, in percentage points. A recovered candidate from outside the two individual selections contributes to the “both wrong” group.

With `python3 -m pip install -e .`, the equivalent installed command is `prm-compare examples/scores.jsonl --heads A B`.

The input also accepts gzip-compressed JSON lines (`.jsonl.gz`). Evaluation requires `correct` on each candidate. Calibration requires only scores. Use global question IDs or include the split in the ID, and keep actual questions disjoint between calibration and evaluation.

## Learn a fuser from frozen features

Install PyTorch on the machine used for fitting. With a suitable PyTorch environment already available, the source tree runs directly with `PYTHONPATH=src`. Alternatively, `python3 -m pip install -e '.[learn]'` installs the package and its learning dependency.

For every candidate, supply an ordered `steps` array. Each step has one probability in [0, 1] for each PRM. The hidden-feature version also takes one frozen representation vector per PRM. Within a PRM, its vector width must be consistent across all inputs. Different PRMs can have different widths. A small synthetic training record is shown with one candidate abbreviated below.

```json
{"candidate_id":0,"correct":1,"steps":[{"probabilities":{"A":0.80,"B":0.63},"hidden":{"A":[0.7,0.2],"B":[0.3,0.8]}}]}
```

The original medical scorer encodes a reasoning prefix through its current step, takes the final layer at the last nonpadding token and feeds that vector to its scalar head. To reuse the feature with a compatible verifier, call `last_token_features(last_hidden_state, attention_mask)` in `prm_complementarity.learn`. Store the vector and the corresponding probability under the same step and candidate IDs. A verifier with its own step-boundary marker should use the hidden state that its reward head actually reads.

```bash
python3 -m prm_complementarity.learn fit examples/features_train.jsonl \
  --heads A B --level step --operator residual --features hidden \
  --epochs 2 --seed 0 --model demo.pt
python3 -m prm_complementarity.learn predict examples/features_apply.jsonl --model demo.pt
```

The first command fits a two-epoch demonstration model. The second outputs one fused score per candidate and the selected ID. Inference also accepts unlabeled candidate sets.

| Choice | Operation |
|---|---|
| Step level | Convert each probability to a clipped logit, standardize per PRM on training steps, and fuse aligned steps. Reduce the result to one trajectory score using a soft-minimum-weighted mean with temperature 0.3. |
| Trajectory level | Aggregate step logits separately for each PRM, standardize the resulting trajectory scores on training candidates, then fuse. In hidden mode each PRM's vectors are averaged across its steps. |
| Fixed weight | Learn one mixing weight shared by all inputs. Equal averaging instead fixes the weight at one half and needs no learned parameter. |
| Gating | Learn an input-dependent mixing weight using a sigmoid. |
| Residual | Start from the equal score average and learn a bounded correction in [−5, 5]. |

Set `--level step` or `trajectory` and `--operator fixed`, `gating` or `residual`. For trajectory scores, set the aggregators in the same order as `--heads`. Use `skip_last_mean` for Correctness and `min` for Progress, Rollout, or MedPRM. The default `--aggregators skip_last_mean min` is for Correctness followed by Progress. `skip_last_mean` averages all logits before the final step and retains the sole logit for a one-step trajectory. Other supported choices are `mean` and `min`. The hidden and score-only settings provide different inputs to the neural fuser. With `--features scores`, the network reads the two standardized scores and their difference. With `--features hidden`, it reads the concatenated vectors. Both use a 96-unit hidden layer with LayerNorm, ReLU, dropout 0.3 and a zero-initialized final layer.

Training uses only questions with both correct and incorrect candidates. For each such pool the loss is a softplus margin between the smooth maximum over wrong candidates and the smooth maximum over correct candidates, with temperature 0.5. Adam updates the model using the average loss over 16 questions at a time. With `--cv`, supply a `fold` integer from 0 to 4 on each training question. For the specified operator and level, the example trainer estimates the refit duration from five training folds, fitting normalization inside each fold, then trains once using all training questions. Choose the pair, method and other hyperparameters with training/validation data before applying the saved checkpoint to the test set.

## Fit to the released MedQA step scores

The repository includes scalar step probabilities from four PRMs on the original fusion split. The example below uses Correctness and Progress. To fit a **score-only** model on these real arrays, export the training and test inputs, then run the same interface on a compute host.

```bash
export PYTHONPATH=src
python3 examples/export_medqa.py --split train | gzip > medqa-train.jsonl.gz
python3 examples/export_medqa.py --split test | gzip > medqa-test.jsonl.gz
python3 -m prm_complementarity.learn fit medqa-train.jsonl.gz \
  --heads Correctness Progress --aggregators skip_last_mean min \
  --level step --operator residual --features scores --cv --model score-residual.pt
python3 -m prm_complementarity.learn predict medqa-test.jsonl.gz \
  --model score-residual.pt > predictions.jsonl
```

Use `--heads` on the exporter to select any two of Correctness, Progress, Rollout and MedPRM. For example, `--heads MedPRM Progress` exports that pair with its recorded candidate slots and aligned steps.

There are 1,117 training questions with 12 sampled slots each, and 1,273 test questions with 32 slots each. A training trajectory may occupy more than one sampled slot. The export preserves these slots and their order, using `candidate_id` for the slot and `trajectory_id` for the original trajectory. The main 73.0% result uses **hidden** representations. Its per-question predictions support the [published result replay](../experiments/medqa/), whereas the scalar release supports fitting a new score-only fuser. The portable trainer reads the requested feature file into memory. For an 8B-scale hidden cache, use a compute host and the experiment-specific training implementation or adapt the loader to stream sharded features.
