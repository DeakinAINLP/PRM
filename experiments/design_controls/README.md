# What changes when the PRM design changes?

[Figure 2](../../paper/fig2_complementarity.pdf) compares candidate rankings across nine PRMs, then tests two design questions. To recompute the figure and both intervals from the underlying records, run from the repository root with NumPy installed:

```sh
python3 experiments/design_controls/reproduce.py --from-records --bootstrap
```

## Figure 2a. Agreement between nine rankings

For each MedQA test question, each PRM ranked the same 32 candidates. We computed Spearman correlation within each question using average ranks for ties and averaged over questions with a defined correlation for that pair. The 36 pair means range from −0.01 to 0.43, with a median of 0.22.

[`native_scores.csv.gz`](data/native_scores.csv.gz) has one row per candidate (1,273 questions × 32 candidates). The first three columns identify the question, the zero-based candidate slot and its binary correctness. Each named PRM column is its native trajectory score. The largest score wins, with ties resolved by the lowest slot. The replay checks all nine Table 2 accuracies and conditional AUCs, and all 36 pair comparisons against the [published values](data/nine_prm_pairs.csv). `both_wrong` counts questions where both first choices are incorrect; `pair_oracle` counts those where either is correct. `headroom` is the oracle accuracy minus that of the stronger member.

## Figure 2b, left. Another training run or another design?

The experiment trained two instances each of Correctness and Progress, using seeds 42 and 43. The same learned fusion architecture was applied to the two same-design pairs and all four cross-design pairs. Each pair used four fusion seeds. The script averages within pairs and then across the pairs in each group. Same-design pairs reach 0.710; mixing Correctness with Progress reaches 0.725. The difference calculated before rounding is +1.6 percentage points.

[`design_predictions.csv.gz`](data/design_predictions.csv.gz) records the selected candidate and binary hit on every question for each of the six pairs and four fuser seeds (30,552 selections). The replay checks each hit against the selected candidate’s label and reconstructs all [24 run accuracies](data/paired_design_accuracy.csv). For each question, it averages the 16 cross-design outcomes and subtracts the average of the eight same-design outcomes. Resampling these 1,273 paired differences 10,000 times (seed 0) gives a gain of 1.59 percentage points, with a 95% interval of [0.68, 2.53].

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
