# Understanding Complementarity among Process Reward Models

**AAAI 2027** · Xungang Gu, Ming Liu, Gang Li, Hua Wang, He Zhang, and Ruohua Xu

[Paper (accepted manuscript)](paper/paper.pdf) · [Reproduce the paper](docs/reproduction.md) · [Analyze your own PRMs](docs/fusion.md) · [Data and models](docs/resources.md)

Two process reward models (PRMs) can reach similar accuracy while selecting different reasoning trajectories. We study nine PRMs on a shared pool of candidates. In the main MedQA experiment, fusing two signals—whether a step is correct and whether it advances the solution—raises selection accuracy from **70.7% to 73.0%**. Some of that gain comes from finding a correct candidate that neither PRM ranked first.

[![Overview of the four design dimensions, nine reward models, shared candidates and fusion experiment](paper/overview.png)](paper/fig1_overview.pdf)

## Reproduce a result

From a checkout of this repository, run the following command with Python 3.9 or newer. The input is the included question-level record for all **1,273 MedQA test questions**. No model download, accelerator, or API key is needed.

```sh
python3 experiments/medqa/reproduce.py
```

The script prints the two panels of Table 3 and the gain breakdown in Figure 3. For Correctness + Progress, questions where one PRM was correct contributed **+1.3** percentage points relative to always following the stronger PRM. Questions where both PRMs were wrong contributed **+2.2**, and questions where both were correct contributed **−1.2**. The three groups account for the **+2.3** points above.

**One question illustrates how fusion helps.** On MedQA test question 114, Correctness ranked candidate 28 first and Progress ranked candidate 7 first. Both answers were wrong. Averaging their rankings over the same 32 candidates selected candidate 6, which was correct. You can inspect the recorded step scores and reproduce those choices in the [worked example](docs/fusion.md). Candidate numbers are zero-based within a question.

## Use the methods

| If you want to… | Start here |
|---|---|
| Measure agreement and error overlap for two PRMs on your own candidates | [Input format and comparison command](docs/fusion.md) |
| Fit a fusion model to step scores or hidden representations | [Fusion operators, training and inference](docs/fusion.md) |
| Recompute a specific paper figure or table | [Figure and table index](docs/reproduction.md) |
| Generate medical candidates, prepare supervision, or score individual steps | [Medical PRM implementations and training recipes](research/medical/README.md) |
| Compare one, two, and three PRMs at matched network capacity | [Three-head fusion and single-head controls](research/multi_prm/README.md) |
| See exactly what the labeling teacher and the student could read | [Paired supervision example and training recipe](research/teacher_scope/README.md) |
| Score mathematical reasoning with two public PRMs | [Mathematical PRMs and hidden fusion](research/math/README.md) |

## Main results

Accuracy is the fraction of questions for which the selected trajectory ends in a correct answer. Learned-fusion results are means over four training seeds. Each comparison uses the same candidates for both PRMs and the fuser.

| Evaluation | Questions × candidates | Stronger member | Fusion | Gain in points (95% interval) |
|---|---:|---:|---:|---:|
| MedQA, Correctness + Progress | 1,273 × 32 | 70.7% | **73.0%** | +2.3 [0.8, 3.9] |
| PubMedQA | 500 × 32 | 59.0% | **67.0%** | +8.0 [4.5, 11.8] |
| MMLU, six medical and life-science subjects | 1,089 × 32 | 79.6% | **80.4%** | +0.8 [−0.8, 2.4] |
| MATH-500 | 500 × 16 | 80.4% | **81.7%** | +1.3 [−0.8, 3.5] |

PubMedQA and MMLU reuse the **frozen MedQA PRMs**. On PubMedQA, transferring the MedQA fuser directly gives 60.1%, and fitting the fuser on 500 target training questions gives 67.0%. MATH-500 uses a different generator and two publicly available math PRMs. The last three intervals are adjusted for the prespecified comparisons in each study. [Task definitions, splits, and complete transfer table](experiments/transfer/README.md)

## Citation

```bibtex
@inproceedings{gu2027prm,
  title     = {Understanding Complementarity among Process Reward Models},
  author    = {Gu, Xungang and Liu, Ming and Li, Gang and Wang, Hua and Zhang, He and Xu, Ruohua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
