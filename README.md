# Understanding Complementarity among Process Reward Models

**AAAI 2027** · [Xungang Gu](https://github.com/guxungang), Ming Liu, Gang Li, Hua Wang, He Zhang, and Ruohua Xu

[Paper](paper/paper.pdf) · [Data and models](docs/resources.md) · [Reproduction guide](docs/reproduction.md)

When two process reward models (PRMs) reach similar accuracy, do they select correct answers on the same questions? We compare nine PRM designs on shared sets of candidate solutions and evaluate learned and training-free ways to combine their scores at the step and trajectory levels. On MedQA, combining a PRM that scores whether a step is correct with one that scores whether it advances the solution raises accuracy from **70.7% to 73.0%**. Fusion can recover a correct solution even when neither PRM ranked it first.

![Overview of the nine PRMs, the shared-candidate evaluation, and the fusion methods](paper/fig1_overview.svg)

## Results

Accuracy is the fraction of questions for which the selected solution is correct. Each pair of PRMs and its fuser rank the same candidates. Fusion results are means over four training seeds.

| Dataset | Test questions | Stronger PRM | Learned fusion | Gain in percentage points (95% CI) |
|---|---:|---:|---:|---:|
| MedQA | 1,273 | 70.7% | **73.0%** | +2.3 [0.8, 3.9] |
| PubMedQA | 500 | 59.0% | **67.0%** | +8.0 [4.5, 11.8] |
| MMLU (six medical and life-science subjects) | 1,089 | 79.6% | **80.4%** | +0.8 [−0.8, 2.4] |
| MATH-500 | 500 | 80.4% | **81.7%** | +1.3 [−0.8, 3.5] |

For PubMedQA and MMLU, we freeze the MedQA PRMs and fit the fuser on the target task. On PubMedQA, the original MedQA fuser scores 60.1%. Refitting on 500 training questions yields 67.0%. MATH-500 uses two public math PRMs, Qwen and Granite. The three transfer intervals are adjusted for multiple comparisons. [Full transfer results](experiments/transfer/README.md)

## Quick start

From the repository root, recompute the MedQA fusion results, design comparisons, and transfer table using Python 3.9+ and the included records.

```sh
python3 experiments/medqa/reproduce.py             # MedQA fusion (Table 3 and Figure 3)
python3 experiments/design_controls/reproduce.py   # PRM design comparisons (Figure 2)
python3 experiments/transfer/reproduce.py          # Cross-task results (Table 5)
```

To compare two PRMs on your own candidates, format their scores as in `examples/scores.jsonl`. This example compares their rankings and evaluates equal-weight rank fusion.

```sh
PYTHONPATH=src python3 -m prm_complementarity compare examples/scores.jsonl --heads A B
```

For the input format, a worked MedQA example, and instructions for training a fuser on step scores or hidden vectors, see the [fusion guide](docs/fusion.md).

## Data and models

The repository includes [candidate scores for all nine PRMs and per-question design comparisons](experiments/design_controls/data/), [MedQA step scores and fusion predictions](experiments/medqa/data/), and [test outcomes for the three transfer datasets](experiments/transfer/outcomes/). The [resource guide](docs/resources.md) lists splits, upstream models and training code. Trained adapters, fuser checkpoints and hidden-state caches are not included.

## Citation

```bibtex
@inproceedings{gu2027prm,
  title     = {Understanding Complementarity among Process Reward Models},
  author    = {Gu, Xungang and Liu, Ming and Li, Gang and Wang, Hua and Zhang, He and Xu, Ruohua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
