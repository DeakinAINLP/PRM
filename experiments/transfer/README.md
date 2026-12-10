# Fusion beyond MedQA (Table 5)

Does a pair of medical PRMs still help on a new task? PubMedQA and MMLU reuse the Correctness and Progress PRMs trained on MedQA. A separate MATH-500 experiment tests the fusion method with two public mathematics PRMs and a different candidate generator.

## Reproduce the table

Run from the repository root. The first command reads the three included CSVs of paired outcomes and requires only Python 3. The second also computes the published confidence intervals with NumPy.

```sh
python3 experiments/transfer/reproduce.py
python3 -m pip install numpy
python3 experiments/transfer/reproduce.py --intervals --seeds
```

| Target | Stronger PRM | Fuser fit on target | Gain (percentage points) | Adjusted 95% interval (points) |
|---|---:|---:|---:|---:|
| PubMedQA | 0.590 (Correctness) | 0.670 | +8.0 | [4.5, 11.8] |
| MMLU, six subjects | 0.796 (Progress) | 0.804 | +0.8 | [−0.8, 2.4] |
| MATH-500 | 0.804 (Qwen) | 0.817 | +1.3 | [−0.8, 3.5] |

The script also computes both native PRM accuracies, majority vote, rank averaging and all four medical transfer conditions. The PubMedQA gain over the stronger member survives correction. On MMLU and MATH-500 the estimated gains are positive, with adjusted intervals spanning zero.

## What each model saw

**PubMedQA.** The frozen [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) policy generated 32 candidate trajectories per question. All selectors scored the same candidates. Each question used its own abstract as evidence and required a yes, no or maybe answer. From the 1,000 expert-labeled PQA-L examples, 500 held-out questions are identified by the official test ground truth. The other 500 trained the target fuser. The question IDs in the split file are PubMed IDs. [PubMedQA data and official splits](https://github.com/pubmedqa/pubmedqa)

**MMLU.** The same frozen policy, medical PRMs and 32-candidate protocol were used without external evidence. The test set includes every test item in anatomy (135), clinical knowledge (265), college biology (144), college medicine (173), medical genetics (100) and professional medicine (272). Target fitting used 132 questions from the official dev and validation splits after removing 19 training entries that repeated test stems and two within-training duplicates. The 1,089 test items form 1,010 distinct normalized-stem groups. Question IDs are `subject/upstream_split/zero_based_row`. [MMLU dataset revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe)

**Medical fuser.** Both PRMs are frozen in every condition. The step-level Residual fuser takes their hidden representations, adds a learned bounded correction to the average standardized step logit, and pools step scores by a soft minimum (temperature 0.3). “Scale” means the mean and standard deviation used to standardize each PRM's score. Medical target fits used five-fold, question-grouped epoch selection on the training split and four fixed fusion seeds. The training folds are in the medical split files.

| CSV column prefix | Score standardization | Fusion weights |
|---|---|---|
| `source_fuser` | MedQA training questions | Fitted on MedQA |
| `target_scale` | Target training questions | Fitted on MedQA |
| `target_weights` | MedQA training questions | Fitted on the target |
| `target_fuser` | Target training questions | Fitted on the target |

**MATH-500.** [Qwen2.5-Math-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct/tree/aafeb0fc6f22cbf0eaeed126eff8be45b0360a35) generated 16 candidates per problem with temperature 0.7, top-p 0.95 and a 2,048-token generation limit. The two frozen scorers were [Qwen2.5-Math-7B-PRM800K](https://huggingface.co/Qwen/Qwen2.5-Math-7B-PRM800K/tree/9d6e292f6ccfd474fa44461ce6d5b80d08d8f3c7) and [Granite-3.3-8B-Math-PRM-v2](https://huggingface.co/ibm-granite/granite-3.3-8b-math-prm-v2/tree/301abdda78cbea2bac9a04653eedf7ab9b3a3959). Both used minimum step score for native trajectory selection. The joint step-level Residual fuser took aligned hidden vectors from both scorers and their standardized step logits. It trained on 500 original MATH training problems and selected its epoch on another 200 training problems held out for validation. It was evaluated on all 500 MATH-500 problems. The 0.817 result is the four-seed mean for this fixed hidden-vector fusion. The ID manifest uses the original MATH paths, so held-out validation items have a `train/` prefix in their question IDs. [MATH-500 test set](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) · [Original MATH benchmark](https://github.com/hendrycks/math)

## Score new medical candidates

[The medical transfer scorer](score_medical.py) applies all four scale/weight conditions to the same Correctness and Progress features for one fusion seed. Supply the source checkpoint and **two target refits** for that seed. One target network was fitted with the MedQA training scale (ST) and the other with the target training scale (TT). Changing only the scale reuses the source network. Each target directory contains its final `MODEL.pt`, `METADATA.json` and `STATS.json`. The source checkpoint is the `cell_step_free.pt` format of the [medical fuser](../../research/medical/fit_fusion.py).

To fit the target checkpoints from labeled training features and score the held-out questions, run the following for one seed. Use `--dataset mmlu` with the six-subject MMLU features for the other medical target. Choose a fresh output directory and the corresponding MedQA source checkpoint for each seed (0–3).

```sh
python3 -m pip install -e '.[learn]' numpy
python3 experiments/transfer/fit_medical.py --dataset pubmedqa --seed 0 \
  --correctness train/correctness/shard_*.pt --progress train/progress/shard_*.pt \
  --source medqa/seed0/cell_step_free.pt --out target/seed0
python3 experiments/transfer/score_medical.py \
  --correctness test/correctness/shard_*.pt --progress test/progress/shard_*.pt \
  --source medqa/seed0/cell_step_free.pt --st target/seed0/ST --tt target/seed0/TT > seed0.jsonl
```

The [target fitting script](fit_medical.py) reads the training IDs and five fold assignments from the supplied dataset's [published split](splits/). For ST it retains the source scale throughout. For TT it estimates moments using every question on the training side of each fold. Both networks start from fresh, matched per-seed initializations and fit on questions with both correct and incorrect candidates. Validation accuracy on all held-out questions selects the earliest best epoch, with a maximum of 30 epochs and patience 6. Each network is refitted on the full training split for the median of its five selected epoch counts.

Each matching pair of CPU PyTorch shards maps question IDs to a `trajs` dictionary. Each candidate contains `step_scores` (probabilities) and `hiddens` (one vector per step). Training shards also need the binary final-answer `label` for each candidate. PubMedQA uses PubMed IDs. MMLU accepts the public `subject/split/row` keys or their original integer cache IDs. Both heads must use the same candidate and step identities, with Correctness candidates stored in their original pool order for tie breaking. The scorer outputs the ordered candidate IDs, every trajectory score and the selected ID for each condition. Test scoring takes no labels. The published outcome CSVs support table reproduction directly. Scoring the original pools from features requires their hidden vectors and fitted checkpoints, which are outside this repository.

## Use the records

- [Question splits](splits/) identify every training, validation and test problem used. In medical training rows, `fold` is the held-out fold (0–4). The mathematics experiment has one fixed development split.
- [Test outcomes](outcomes/) contain one row per question. Each method column is 1 if its first-ranked candidate has the correct final answer and 0 otherwise. A suffix `_0` through `_3` denotes the fusion-training seed. Deterministic baselines have one column. The records support post-scoring evaluation without raw problem text, sampled trajectories, hidden features or model inference.
- In the medical files, `correctness_only` and `progress_only` are target-trained, capacity-matched single-PRM rerankers. `source_score_average` and `target_score_average` are equal averages with source and target standardization respectively. In the mathematics file, `qwen_only` and `granite_only` use a single head with matched network capacity. Columns beginning `score_step` or `score_trajectory` use scalar scores at the indicated level. `fitted_rank` learns a global weighting on training ranks, whereas `rank_average` gives each model equal weight.
- `group_id` preserves the resampling order used for the published intervals. Medical IDs index distinct normalized stems in the original bootstrap order. Mathematics IDs index individual problems in the evaluated order. Group IDs are local to each dataset.

## How the intervals are computed

For each question, average the four binary hits for the target-fit fuser and subtract the stronger native PRM's binary hit. Resample groups with replacement 20,000 times. Each sampled group contributes all its question-level differences and its full question count. This keeps repeated MMLU stems together while giving each test question equal weight in the point estimate.

The medical bootstrap used Python's `random.Random(20261025).choices`. Its primary family comprises the target-fit fuser against Correctness, Progress and the unadapted MedQA fuser (three comparisons). The mathematics bootstrap used NumPy's `RandomState(20261031).randint`. Its six comparisons were against the two native heads, two matched single-head networks, fitted rank fusion and the step-level score-only Residual fuser. In each family of size *m*, the adjusted limits are the linear-interpolated bootstrap quantiles at 0.05/(2*m*) and 1 − 0.05/(2*m*).
