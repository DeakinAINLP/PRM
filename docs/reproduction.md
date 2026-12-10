# Reproducing the paper

Run commands from the repository root. The table and figure numbers refer to [Understanding Complementarity among Process Reward Models](../paper/paper.pdf). A **candidate** is one complete reasoning trajectory for a question. All PRMs in a comparison rank the same candidates. **Selection accuracy** asks whether the chosen candidate ends in a correct answer, giving each question equal weight. A paired gain is measured against the stronger member of that particular pair in that experiment.

| Paper location | Inputs and calculation | Where to start |
|---|---|---|
| Table 1 and Figure 1 | Four dimensions, nine designs, each head’s supervision, inference input and aggregator | [Model recipes and source](../research/medical/README.md) · [Overview figure](../paper/fig1_overview.svg) |
| Table 2 | Reported single-head selection accuracies and conditional within-question AUC. The released CSV contains the full-precision summary used for the rounded paper values. To compute native metrics on new candidate caches, use the scoring program. | [Nine-head table](../experiments/medqa/data/single_prm_metrics.csv) · [Native-score analysis](../research/medical/compare_channels.py) |
| Figure 2a | Full-precision statistics for all 36 pairs. The summary reproduces the pair matrix; fresh estimation of all cells needs nine native candidate-score caches. | [Pairwise data](../experiments/design_controls/data/nine_prm_pairs.csv) · [Redraw Figure 2](../paper/plot_figure2.py) · [Design comparisons](../experiments/design_controls/README.md) |
| Figure 2b | Same-design and cross-design pairings; separate controlled experiment comparing prefix-only and full-view teachers. The student always sees the prefix. | [Reproduction, inputs and interval definitions](../experiments/design_controls/README.md) · [Paired teacher inputs](../research/teacher_scope/README.md) · [Paper figure](../paper/fig2_complementarity.pdf) |
| Table 3a | Five fixed pairs, six learned configurations, four seeds. Configuration selection uses training folds. All test accuracies are recomputed from per-question hits. | [MedQA reproduction](../experiments/medqa/README.md) · [Original training implementation](../research/medical/fit_fusion.py) |
| Figure 3 | Changes in accuracy when one, neither, or both single heads select correctly; computed for all five pairs under step-level Residual. | [Run the decomposition](../experiments/medqa/reproduce.py) · [Redraw from the records](../paper/plot_figure3.py) · [Paper figure](../paper/fig3_gains_losses.pdf) |
| Table 3b | Four separately trained PRMs; 750 disjoint questions for fitting or selecting fusers. Reproduces selection among six pairs × two score representations, three-head results and matched-capacity comparisons. | [Question-disjoint MedQA experiment](../experiments/medqa/README.md) · [Matched-capacity training code](../research/multi_prm/README.md) |
| Table 4 | Resource and accuracy comparisons with other published 8B medical systems; those entries are attributed to their papers. | [Table and citations in the manuscript](../paper/paper.pdf) |
| Table 5 | Three target tasks, both single heads, voting, rank averaging, four medical transfer conditions, hidden-vector math fusion, and paired intervals. | [Reproduce Table 5](../experiments/transfer/README.md) · [Score medical candidates](../experiments/transfer/README.md#score-new-medical-candidates) · [Math pipeline](../research/math/README.md) |

### Commands

```sh
python3 experiments/medqa/reproduce.py
python3 experiments/medqa/step_average.py
python3 experiments/design_controls/reproduce.py
python3 experiments/transfer/reproduce.py
```

The commands above read numerical records already in the repository. For optional confidence-interval calculations and plotting, install NumPy and Matplotlib in a Python environment:

```sh
python3 -m pip install numpy matplotlib
python3 experiments/medqa/bootstrap.py --headline-only  # MedQA, learned Correctness + Progress
python3 experiments/medqa/bootstrap.py                  # All reported comparisons in the replay
python3 experiments/design_controls/reproduce.py --bootstrap
python3 experiments/transfer/reproduce.py --intervals --seeds
python3 paper/plot_figure2.py --output outputs/figure2.pdf
python3 paper/plot_figure3.py --output outputs/figure3.pdf
```

### Reading the protocols

- **Original MedQA study (Table 3a).** The reference implementation estimates score normalization once on the 1,117 fusion-training questions (12 slots each) and uses that scale across the training folds. Evaluation uses 32 slots on each of 1,273 test questions. Table 2 reports the native channel evaluation; Table 3a uses the separate scores recorded for fusion.
- **Question-disjoint MedQA study (Table 3b).** The PRM training questions are disjoint from the 750 questions used for fuser selection or fitting. Out-of-fold decisions determine the selected pair and score representation before testing. This experiment has its own single-head accuracies.
- **Transfer (Table 5).** Medical PRMs are frozen across tasks. The table varies the source of score normalization and fuser weights. Mathematics uses a new generator, two frozen mathematics PRMs and a target fuser. Candidate counts, supervision and uncertainty calculations are specified per task.
- **What the inputs let you repeat.** A per-question hit is enough to recompute accuracy and paired comparisons. Candidate- and step-level scores support recomputing selections and applying other score-only fusers. Re-fitting a hidden-vector network additionally needs hidden vectors or access to the relevant scorers.

### Additional medical step scores

The [MedQA data directory](../experiments/medqa/data/) includes two complementary sets of numeric JSON Lines files. The `copr_*_step_scores` files contain Correctness and Progress. The `medprm_rollout_*` files contain `medprm_steps` and `rollout_steps`. Join records within a split on integer `question_id`, and check their `candidate_ids` and `correct` arrays match **in order**. Each score array contains one list of step probabilities per candidate slot. The 12 training slots can repeat a trajectory, so preserve slot order and multiplicity. Training rows also carry the original fold. The four score series come from the original fusion experiment in Table 3a.

### Verify downloaded inputs

[MANIFEST.sha256](../MANIFEST.sha256) lists the SHA-256 digest of each released experiment input, medical split file, teacher rubric, and the manuscript and its three figures. From the repository root, run `shasum -a 256 -c MANIFEST.sha256` on macOS or `sha256sum -c MANIFEST.sha256` on Linux.
