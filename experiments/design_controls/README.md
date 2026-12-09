# What changes when the PRM design changes?

[Figure 2](../../paper/fig2_complementarity.pdf) compares candidate rankings across nine PRMs, then tests two design questions. Run the following command from the repository root:

```sh
python3 experiments/design_controls/reproduce.py
```

## Figure 2a. Agreement between nine rankings

For each MedQA test question, each PRM ranked the same 32 candidates. We computed Spearman correlation within each question using average ranks for ties and averaged over questions with a defined correlation for that pair. The 36 pair means range from −0.01 to 0.43, with a median of 0.22.

[`nine_prm_pairs.csv`](data/nine_prm_pairs.csv) contains the full-precision pair summaries from the score audit. `both_wrong` is the fraction of questions on which neither member selected a correct trajectory. `pair_oracle` is the fraction on which at least one did. `headroom` subtracts the stronger member's accuracy from this oracle. These quantities refer to the members' first choices. The script summarizes the archived 36 pair means. A fresh nine-head correlation matrix requires candidate-level rankings for all nine models.

## Figure 2b, left. Another training run or another design?

The experiment trained two instances each of Correctness and Progress, using seeds 42 and 43. The same learned fusion architecture was applied to the two same-design pairs and all four cross-design pairs. Each pair used four fusion seeds. The script averages within pairs and then across the pairs in each group. Same-design pairs reach 0.710; mixing Correctness with Progress reaches 0.725. The difference calculated before rounding is +1.6 percentage points.

[`paired_design_accuracy.csv`](data/paired_design_accuracy.csv) contains one test accuracy per pair and fuser seed. The accompanying [intervals](data/published_intervals.json) include the recorded paired-question interval for the group difference; the 24 seed-level accuracies suffice to recover the group means. Resampling those 24 accuracies would treat overlapping systems as independent experiments and would estimate a different quantity.

## Figure 2b, right. How far ahead can the teacher read?

The same teacher labeled the same steps under two conditions. In one it saw the reasoning only through the current step; in the other it could also see later steps. Both conditions hid the gold answer. For each matched seed, two students saw identical prefixes and shared initialization, training order and optimization settings. Only their supervision differed. Each student then ranked the same 32 test candidates as the reference Correctness and MedPRM channels.

| Teacher view | Mean correlation with Correctness | Mean correlation with MedPRM |
|---|---:|---:|
| Prefix through current step | .310 | .346 |
| Full reasoning | .291 | .358 |

The gap between agreement with MedPRM and agreement with Correctness widens by **0.0309** with full-view labels. The adjusted 95% interval is **[0.0190, 0.0427]**. To replay the interval with NumPy, run:

```sh
python3 experiments/design_controls/reproduce.py --bootstrap
```

[`teacher_scope_test.csv.gz`](data/teacher_scope_test.csv.gz) includes a row for each question, teacher view and matched student seed (1,273 × 2 × 2). `rho_correctness` and `rho_medprm` are the within-question Spearman correlations, with a value of zero assigned to undefined correlations under the prespecified analysis. `student_hit`, `correctness_hit` and `rank_fusion_hit` are binary selection outcomes. `group` specifies the order of normalized question groups used in the bootstrap. The script calculates the change in correlation gap within each matched question, averages the two seeds and resamples question groups 20,000 times. The interval uses the Bonferroni adjustment for the two primary comparisons.
