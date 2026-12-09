# Medical process reward models

These programs generate and score candidate reasoning trajectories, train the medical reward heads, and fit the original two-head fusion network. To verify the published results on a CPU, start with the [MedQA results](../../experiments/medqa/README.md). The training programs below are for users with a model runtime, candidate pools and the corresponding supervision.

## Nine reward designs

The names below follow Table 1. The *teacher* creates training labels. At inference, a step scorer receives the reasoning up to the current step. Gold answers are used to grade finished candidates or to construct labels for designated heads.

| PRM | What gives a step its signal | Default trajectory aggregation | Implementation |
|---|---|---|---|
| Confidence | Frozen policy’s token distributions | Token mean | [Confidence scoring](score_confidence.py) |
| Likelihood | Change in the gold option’s log-likelihood margin from the question-only baseline; a student learns this target | Product | [Label construction](label_likelihood.py), [scalar training](train_scalar.py) |
| Implicit | Log probability ratio of an outcome-trained adapter to the frozen policy | Minimum | [Training](train_implicit.py), [scoring](score_implicit.py) |
| Rollout | Fraction of sampled continuations from the prefix reaching the correct answer | Minimum | [Rollout labels](label_rollout.py), [scalar training](train_scalar.py) |
| Tree | Reachability backed up through a search tree | Minimum | [Tree labels](label_tree.py), [scalar training](train_scalar.py) |
| Correctness | A gold-aware teacher judges local validity from the prefix and retrieved evidence | Mean excluding the last step | [Teacher prompts](teacher_prompts.py), [scalar training](train_scalar.py) |
| Progress | A gold-blind teacher grades steps as progress, neutral or regression using the full trajectory | Minimum | [Teacher prompts](teacher_prompts.py), [scalar training](train_scalar.py) |
| Generative | A student writes a critique and predicts a verdict for each step | Minimum | [Supervised fine-tuning](train_generative.py), [verdict scoring](score_generative.py) |
| MedPRM | A student learns from the upstream Med-PRM step labels with evidence | Minimum | [Upstream-label conversion](prepare_medprm.py), [scalar training](train_scalar.py) |

All six scalar heads use a LoRA adapter and a scalar MLP. The two input layouts are called `correctness` (with evidence) and `reachability` (without evidence) in the training and scoring commands. The latter layout is used by Progress, Rollout, Tree and Likelihood. MedPRM uses the evidence layout with the minimum aggregator. The raw-score aggregator in Table 2 and the step-logit inputs to the learned fusion models in Table 3a are distinct. [Source data, model cards and attribution](../../docs/resources.md)

## A medical candidate pool

Run these examples from the repository root on a model server. Supply a local model directory or obtain access to the [Llama 3.1 8B Instruct base](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct). The medical pipeline uses PyTorch, Transformers, PEFT and NumPy. The vLLM generator is optional; its alternative is the Hugging Face generator. Match the accelerator backend to your installation. The paper used Ascend for the large-model jobs.

The generator reads JSON Lines. Each row has an integer `question_id`, a `question` string, ordered `options` strings, the uppercase gold `answer` letter, and optionally `related_docs` in retrieval order. The answer is used to grade candidates after generation. The standard MedQA test pool contains 32 candidate slots per question. The reference programs use the test split’s numeric IDs; a new pool requires its own ID list.

```sh
python research/medical/generate.py --test_path inputs/medqa_test.jsonl \
  --model_path models/Llama-3.1-8B-Instruct --backend vllm \
  --n_samples 32 --output_dir outputs/medqa_test
```

The output `bon_trajectories.jsonl` stores each candidate’s slot, text, steps and extracted final answer. Generate a pool once and use that same file for every PRM. A freshly sampled pool constitutes a new run. Use the deposited numerical records for the paper’s exact selections.

## Train and apply a scalar PRM

Prepare the labeled rows for the chosen design. For the evidence layout, each row supplies `input_with_evi` and a scalar target `y_rag`. For the evidence-free layout, each row supplies `full_question`, the cumulative `prefix_full` and a scalar `target`. Progress grades map to 1, 0.5 and 0. The six scalar PRMs in the paper used 16,000 labeled steps apiece. The teacher prompts are provided as templates; teacher calls are a separate labeling stage.

```sh
python research/medical/train_scalar.py --head_type correctness \
  --labels_file inputs/correctness_steps.jsonl --max_rows 16000 \
  --model models/Llama-3.1-8B-Instruct --device npu:0 --out outputs/correctness

python research/medical/score_scalar.py --head_type correctness --method_name Correctness \
  --adapter outputs/correctness --model models/Llama-3.1-8B-Instruct \
  --bon outputs/medqa_test/bon_trajectories.jsonl --split test1273 \
  --max_traj_per_q 32 --top_k 5 --device npu:0 --out outputs/correctness_scores.pt
```

For the Progress scorer use `--head_type reachability --method_name Progress` and its own adapter. For the MedPRM scorer use `--head_type correctness --method_name MedPRM --default_agg min` and its own adapter. Save one scoring cache per channel. [Native-score analysis](compare_channels.py) takes caches from the same run and computes single-model and pairwise metrics. The paper’s 36-pair matrix uses within-question Spearman correlation with average ranks for ties and excludes questions with a constant ranking. See the [design comparison](../../experiments/design_controls/README.md) and the [score-format example](../../docs/fusion.md).

## Fit the Table 3a operators

1. Use [build_fusion_bags.py](build_fusion_bags.py) with `--bon`, `--coverage` and `--out` on the training split. Coverage lists the trajectories used for PRM supervision. Reference bags exclude these trajectories, retain mixed outcomes, and store the cross-validation fold and candidate slot order.
2. Run [extract_features.py](extract_features.py) once for each head. Supply its input layout, adapter, base model, the training candidate file, `--bags` and `--out_dir`. Repeat on the test candidate file with `--split test1273` in place of `--bags`. This writes aligned step scores and hidden vectors keyed by question and trajectory.
3. Run the original five-fold training and refit on the model server. The command below illustrates one training seed; the reported average uses seeds 0, 1, 2 and 3 with separate output directories.

```sh
python research/medical/fit_fusion.py --seed 0 --bags inputs/fusion_bags.jsonl \
  --hidden_a features/correctness_train --hidden_b features/progress_train \
  --agg_a skip_last_mean --agg_b min --out_dir outputs/copr_seed0 \
  --eval_test features/correctness_test features/progress_test
```

Checkpoint keys preserve the training code’s naming. `step_comp` and `traj_comp` are Fixed weight, `*_gate` denotes Gating, and `step_free` and `traj_free` are Residual. Fixed weight learns one coefficient. Equal-weight score or rank averaging requires no learned coefficient. Raw trajectories, full medical adapters, and hidden tensor shards are external inputs to this training route. The [score-only replay](../../experiments/medqa/README.md) uses the included probabilities.
