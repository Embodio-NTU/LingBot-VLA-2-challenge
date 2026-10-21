# Paired exploratory evaluation

Target trajectory memory; BF16 vision FA2 / action eager; fixed-order MoE; H50, flow10; synchronous execution with no smoothing or fusion.
Clean-only training. These paired, expert-prefiltered runs are not the official 10,000-episode evaluation.

| Group | Setting | Success / valid | Rate [95% CI] | Invalid / runtime error | History inference use |
| --- | --- | ---: | --- | ---: | ---: |
| C-control10k-k20-normal | clean | 84/120 | 70.0% [61.6, 78.3] | 0 / 0 | 0/1244 |
| C-control10k-k20-normal | randomized | 31/120 | 25.8% [18.3, 34.2] | 0 / 0 | 0/1893 |
| C-control10k-k35-normal | clean | 102/120 | 85.0% [79.2, 90.8] | 0 / 0 | 0/523 |
| C-control10k-k35-normal | randomized | 35/120 | 29.2% [21.7, 38.3] | 0 / 0 | 0/1094 |
| C-history10k-k20-normal | clean | 78/120 | 65.0% [55.8, 73.3] | 0 / 0 | 1082/1322 |
| C-history10k-k20-normal | randomized | 33/120 | 27.5% [20.0, 35.8] | 0 / 0 | 1616/1856 |
| C-history10k-k35-normal | clean | 106/120 | 88.3% [82.5, 93.3] | 0 / 0 | 389/509 |
| C-history10k-k35-normal | randomized | 40/120 | 33.3% [25.0, 42.5] | 0 / 0 | 930/1050 |

| A − B | Setting | Tasks excluded | Paired n | Difference [95% CI], pp | Exact McNemar p |
| --- | --- | --- | ---: | --- | ---: |
| C-control10k-k20-normal − C-control10k-k35-normal | clean | none | 120 | -15.0 [-23.3, -6.7] | 0.00053352 |
| C-control10k-k20-normal − C-control10k-k35-normal | randomized | none | 120 | -3.3 [-8.3, 1.7] | 0.34375 |
| C-control10k-k20-normal − C-history10k-k20-normal | clean | none | 120 | +5.0 [-4.2, 15.0] | 0.37709 |
| C-control10k-k20-normal − C-history10k-k20-normal | randomized | none | 120 | -1.7 [-5.0, 1.7] | 0.625 |
| C-control10k-k20-normal − C-history10k-k35-normal | clean | none | 120 | -18.3 [-26.7, -9.2] | 0.00011307 |
| C-control10k-k20-normal − C-history10k-k35-normal | randomized | none | 120 | -7.5 [-13.3, -2.5] | 0.022461 |
| C-control10k-k35-normal − C-history10k-k20-normal | clean | none | 120 | +20.0 [10.0, 30.0] | 0.00038813 |
| C-control10k-k35-normal − C-history10k-k20-normal | randomized | none | 120 | +1.7 [-4.2, 8.3] | 0.79053 |
| C-control10k-k35-normal − C-history10k-k35-normal | clean | none | 120 | -3.3 [-10.8, 3.3] | 0.48068 |
| C-control10k-k35-normal − C-history10k-k35-normal | randomized | none | 120 | -4.2 [-9.2, 0.8] | 0.17969 |
| C-history10k-k20-normal − C-history10k-k35-normal | clean | none | 120 | -23.3 [-32.5, -15.0] | 7.6601e-07 |
| C-history10k-k20-normal − C-history10k-k35-normal | randomized | none | 120 | -5.8 [-10.8, -0.8] | 0.06543 |

1000 pooled paired task-seed bootstrap draws, seed20261017; task-stratified sensitivity intervals remain in JSON. Non-significance means no detected degradation, not proven non-inferiority. All statuses and denominators remain in episodes.csv.

```json
{
  "k": 35,
  "reason": "Largest randomized gain among configurations passing the clean gate",
  "risk": false,
  "results": {
    "20": {
      "clean": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.65,
        "b_success": 0.7,
        "delta": -0.05,
        "a_ci": [
          0.5583333333333333,
          0.7333333333333333
        ],
        "b_ci": [
          0.6164583333333333,
          0.7833333333333333
        ],
        "delta_ci": [
          -0.15,
          0.041666666666666664
        ],
        "wins": 13,
        "losses": 19,
        "mcnemar_exact_p": 0.37708558747544885,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          -0.1252083333333333,
          0.025000000000000022
        ],
        "macro_delta": -0.05000000000000001,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "randomized": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.275,
        "b_success": 0.25833333333333336,
        "delta": 0.016666666666666666,
        "a_ci": [
          0.2,
          0.35833333333333334
        ],
        "b_ci": [
          0.18333333333333332,
          0.3416666666666667
        ],
        "delta_ci": [
          -0.016666666666666666,
          0.05
        ],
        "wins": 3,
        "losses": 1,
        "mcnemar_exact_p": 0.625,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          -0.008333333333333415,
          0.04999999999999999
        ],
        "macro_delta": 0.01666666666666668,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "clean_gate": true
    },
    "35": {
      "clean": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.8833333333333333,
        "b_success": 0.85,
        "delta": 0.03333333333333333,
        "a_ci": [
          0.825,
          0.9333333333333333
        ],
        "b_ci": [
          0.7916666666666666,
          0.9083333333333333
        ],
        "delta_ci": [
          -0.03333333333333333,
          0.10833333333333334
        ],
        "wins": 11,
        "losses": 7,
        "mcnemar_exact_p": 0.480682373046875,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          -0.033333333333333215,
          0.09166666666666679
        ],
        "macro_delta": 0.033333333333333326,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "randomized": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.3333333333333333,
        "b_success": 0.2916666666666667,
        "delta": 0.041666666666666664,
        "a_ci": [
          0.25,
          0.425
        ],
        "b_ci": [
          0.21666666666666667,
          0.38333333333333336
        ],
        "delta_ci": [
          -0.008333333333333333,
          0.09166666666666666
        ],
        "wins": 7,
        "losses": 2,
        "mcnemar_exact_p": 0.1796875,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          0.0,
          0.09166666666666662
        ],
        "macro_delta": 0.041666666666666685,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "clean_gate": true
    }
  },
  "randomized_gain_interaction": null,
  "append_k10": false
}
```
