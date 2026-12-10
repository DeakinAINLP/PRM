# Mathematics: generate candidates, score steps, and fit a Residual fuser

In the MATH-500 experiment, one policy sampled 16 solutions to each problem. Two independently released math PRMs then scored every step of every solution. Only the small fusion network was trained. Its four-seed test accuracy was 0.817, compared with 0.804 for Qwen and 0.786 for Granite. For the exact published per-question outcomes and adjusted interval, use the [Table 5 replay](../../experiments/transfer/README.md).

Use `prepare.py` to generate or score candidate pools, `grade.py` to compare candidates’ final answers with references, and `fit.py` to train or evaluate the hidden-vector fuser. You can also start with your own 16-candidate pools or compatible precomputed features.

## Models and environment

| Role | Snapshot used in the paper | What the program reads |
|---|---|---|
| Generator | [Qwen2.5-Math-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct/tree/aafeb0fc6f22cbf0eaeed126eff8be45b0360a35) | Problem |
| First PRM | [Qwen2.5-Math-7B-PRM800K](https://huggingface.co/Qwen/Qwen2.5-Math-7B-PRM800K/tree/9d6e292f6ccfd474fa44461ce6d5b80d08d8f3c7) | Problem and candidate |
| Second PRM | [Granite-3.3-8B-Math-PRM-v2](https://huggingface.co/ibm-granite/granite-3.3-8b-math-prm-v2/tree/301abdda78cbea2bac9a04653eedf7ab9b3a3959) | Problem and candidate |

Run these commands on a server with Python, PyTorch and NumPy. The inference programs also use Transformers, Accelerate, safetensors and a backend-supported PyTorch installation. The experiment used Transformers 5.5.3, an Ascend NPU, BF16 model weights and SDPA attention. Install the matching `torch_npu` package for Ascend. The loader also accepts CUDA devices and CPU. Full-size inference parity for those alternative backends has not been established. All model loads use local snapshots with remote model code disabled.

The commands below run from this directory. Set `GENERATOR`, `QWEN_PRM` and `GRANITE_PRM` to the three local model directories, and `DEVICE` to the accelerator, for example `npu:0`.

## 1. Generate one shared pool per problem

Write `train.jsonl`, `dev.jsonl`, and `test.jsonl`. Each line contains a string `question_id` and its `problem`. To reconstruct the paper's splits, use the [exact question IDs](../../experiments/transfer/splits/math500.csv) in their listed order. Training and validation used distinct problems from original MATH (500/200). Testing used all 500 [MATH-500 problems](https://huggingface.co/datasets/HuggingFaceH4/MATH-500). The question ID is the original MATH path, such as `test/algebra/1004.json`.

```sh
for split in train dev test; do
  python prepare.py generate --model "$GENERATOR" --device "$DEVICE" \
    --split "$split" --input "$split.jsonl" --output "pools/$split"
done
```

The generator uses the native chat template, temperature 0.7, top-p 0.95 and at most 2,048 new tokens. It returns all 16 samples in generation order, including length stops. A deterministic seed derived from the split and question ID identifies each sampling call. Each pool record contains `question_id`, `problem`, `candidates` (an ordered list of strings) and `pool_id` (a digest of those three fields). Existing candidate collections can be supplied as JSONL using the same first three fields. Calling `pool_id(row)` in `prepare.py` calculates the digest. Newly sampled pools can differ across inference environments.

## 2. Extract scores and hidden vectors

```sh
python prepare.py score --head qwen_prm --model "$QWEN_PRM" --device "$DEVICE" \
  --input pools/train pools/dev --output features/fit/qwen_prm
python prepare.py score --head granite_prm --model "$GRANITE_PRM" --device "$DEVICE" \
  --input pools/train pools/dev --output features/fit/granite_prm
```

A step is a nonempty paragraph separated by a literal double newline. The Qwen scorer inserts `<extra_0>` after each step and reads the positive probability from its two-class MLP. The Granite template asks whether the response is correct so far after each step. The scorer reads the probability of `Y` over the entire vocabulary at the position immediately before the assistant's answer. The template's date is fixed to match the evaluation. Both scorers return the corresponding last-layer backbone vector at each scoring position.

Each head produces one NumPy `.npz` per question, named with the SHA-256 of the UTF-8 question ID. Archives contain `question_id`, `pool_id`, `head`, flattened float step `probabilities`, `hidden` and `offsets`. The `hidden` array stores BF16 bit patterns as unsigned 16-bit integers, with width 3,584 (Qwen) or 4,096 (Granite). The 17 offsets delimit the 16 candidates in the flat step arrays. Both heads must have identical pool identity and step boundaries. Generation and scoring write complete questions atomically and can resume with the same inputs, device and snapshot.

## 3. Fit the fuser with training outcomes

Create `references/train.jsonl`, `references/dev.jsonl` and `references/test.jsonl` with `question_id` and a string `answer` in the [published split order](../../experiments/transfer/splits/math500.csv). For MATH records containing a worked solution only, `boxed_answer(solution)` in `grade.py` extracts its final boxed answer. Keep reference answers separate from model inputs.

Use the [original PRM800K grader](https://github.com/openai/prm800k/tree/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/grading) at revision `7ecc794703b2877f63226f2477a49b34f9b25163`. Set `GRADER_ROOT` to the checkout's `prm800k/` directory containing `grading/`. The evaluation used `sympy==1.13.3`, `mpmath==1.3.0` and `pylatexenc==2.10`. Run the symbolic grader in an isolated Linux CPU environment. The last `\boxed` or `\fbox` is used; an absent or unfinished final box scores zero. Each symbolic comparison has a three-second budget.

```sh
for split in train dev; do
  python grade.py --pools "pools/$split" --references "references/$split.jsonl" \
    --grader-root "$GRADER_ROOT" --output "grades/$split.jsonl"
done
for seed in 0 1 2 3; do
  python fit.py train --features features/fit --train grades/train.jsonl \
    --dev grades/dev.jsonl --cell joint --seed "$seed" --output "models/joint-$seed.pt"
done
```

The model standardizes both step logits using training-set moments. It concatenates the two hidden vectors and applies LayerNorm, a 96-unit ReLU layer, dropout 0.3 and a scalar output layer initialized to zero. The correction is clipped to [−5, 5] and added to the mean of the two standardized logits. A soft-minimum weighted mean (temperature 0.3) aggregates those steps into one candidate score. The loss averages logistic losses for every correct–incorrect candidate pair within each question and then averages questions. Questions with no such pairs contribute zero. Training uses Adam, learning rate 0.003, batches of 16 questions, gradient clipping at 1.0 and 30 epochs. Validation selects the earliest maximum accuracy including epoch zero. To fit the matched single-head control, set `--cell qwen_only` or `--cell granite_only`.

## 4. Evaluate the selected checkpoints

```sh
python prepare.py score --head qwen_prm --model "$QWEN_PRM" --device "$DEVICE" \
  --input pools/test --output features/test/qwen_prm
python prepare.py score --head granite_prm --model "$GRANITE_PRM" --device "$DEVICE" \
  --input pools/test --output features/test/granite_prm
python grade.py --pools pools/test --references references/test.jsonl \
  --grader-root "$GRADER_ROOT" --output grades/test.jsonl
for seed in 0 1 2 3; do
  python fit.py evaluate --features features/test --test grades/test.jsonl \
    --checkpoint "models/joint-$seed.pt" --output "predictions/joint-$seed.jsonl"
done
```

Each grade record contains the question ID, the pool digest and 16 binary candidate outcomes in generation order. The test run uses the saved training means, standard deviations and selected weights. For features produced by `prepare.py`, the checkpoint also binds each scorer to its weights and tokenizer digest; evaluation checks these against the test feature directories. Each prediction records the question ID, selected candidate index (zero-based) and final-answer correctness. The paper averages the four seed-specific accuracies. To repeat selection on the recorded test outcomes, use the Table 5 replay. Training from features requires newly generated candidates and features or equivalent precomputed inputs.
