# One, two or three PRMs at the same network capacity

Table 3b asks how much an additional PRM contributes when the learned fuser keeps the same architecture. This module fits the matched step-level Residual network using user-supplied frozen features. For an immediate replay of the paper's accuracies and paired intervals from the published predictions, see [the MedQA experiment](../../experiments/medqa/README.md).

The network always has three input slots, ordered **Correctness, Progress, MedPRM**. Each active PRM supplies its hidden state and step probability. For a missing slot, the network receives the mean hidden state of the active PRMs at that step. The base score also averages only the active PRMs' standardized step logits. With MedPRM alone, all three slots therefore receive the same MedPRM vector. With all three heads active, each slot contains a different PRM's vector.

A LayerNorm and a 96-unit hidden layer (ReLU, dropout 0.3) predict a correction bounded to [−5, 5]. The output layer starts at zero. For the paper’s 4,096-dimensional features this gives **1,204,417 parameters** in every condition. After adding the correction to the base score, the fuser pools steps using a softmin-weighted mean at temperature 0.3. Each training question containing both kinds of outcome contributes one loss contrasting its correct and incorrect trajectories. The strongest member reached 69.0%, the capacity-matched MedPRM-only network 68.3%, the training-selected learned pair 69.5%, and the three-head network 71.5%.

## Input format

Each JSON Lines manifest row identifies one question, its normalized question group and a relative path to its feature file. Training rows also include the held-out fold (0–4). Use group IDs that are stable across splits. The loader checks for overlap between fitting and evaluation groups.

```json
{"question_id":"medqa-train-23","group_id":"group-236","fold":2,"features":"tensors/question-23.pt"}
```

Each per-question file is a `torch.save` dictionary of plain values and CPU tensors:

| Key | Shape and meaning |
|---|---|
| `question_id` | Same identifier as the manifest. |
| `candidate_ids` | 32 distinct integer IDs in ascending order. A score tie selects the first candidate in this order. |
| `correct` | Training only: a list of 32 binary final-answer outcomes aligned to `candidate_ids`. |
| `probabilities` | Dictionary keyed by `correctness`, `progress`, or `medprm`. Each supplied head has a list of 32 one-dimensional tensors or lists containing one probability per step. |
| `hidden` | Same head keys and candidate order. Each entry is a list of 32 tensors, one per trajectory, shaped `[number_of_steps, hidden_width]`. Widths must match across active heads. |

Only heads named on the command line are used. Each input file must contain all active heads. The paper’s original hidden tensors and base weights are not included. The [synthetic smoke test](smoke_test.py) writes a complete small input example and runs the fit and predict commands on CPU.

## Run

Use Python with PyTorch and NumPy. Run from the repository root:

```sh
python research/multi_prm/smoke_test.py

python research/multi_prm/run.py fit --train train.jsonl \
  --heads correctness progress medprm --seed 0 --model triple-seed0.pt
python research/multi_prm/run.py predict --input test.jsonl \
  --model triple-seed0.pt --output triple-seed0.jsonl
```

Use `--heads medprm` for the matched single-head control and `--heads correctness progress` for the two-head example. The five learned conditions were the three possible pairs of these heads, the three-head combination and MedPRM alone. All use Adam with learning rate 0.003, 16-question batches, mixed-outcome training questions in manifest order and 30 epochs. Standardization uses all fitting questions in the respective training split. The optimizer uses the subset with both correct and wrong trajectories.

To evaluate on a held-out training fold, add `--hold-out-fold 2 --oof-predictions fold2.jsonl` to `fit`; choose distinct checkpoint names for each run. The original protocol repeated this for five folds and seeds 0–3, then refit each configuration and seed on all 750 questions. Pair selection used mean out-of-fold selection accuracy, with ties resolved in the order Correctness + MedPRM, Correctness + Progress, Progress + MedPRM. For testing, score the 1,273 questions with each full-data refit. The published accuracy averages four seed-level hit rates. The portable fitter loads its feature files into CPU memory, so size available RAM for the hidden tensors and fit one experiment at a time.
