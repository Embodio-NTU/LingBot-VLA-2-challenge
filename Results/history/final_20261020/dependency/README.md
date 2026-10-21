# Paired exploratory evaluation

Target trajectory memory; BF16 vision FA2 / action eager; fixed-order MoE; H50, flow10; synchronous execution with no smoothing or fusion.
Clean-only training. These paired, expert-prefiltered runs are not the official 10,000-episode evaluation.

| Group | Setting | Success / valid | Rate [95% CI] | Invalid / runtime error | History inference use |
| --- | --- | ---: | --- | ---: | ---: |
| dependency-history10k-k35-off | clean | 105/120 | 87.5% [80.8, 92.5] | 0 / 0 | 0/514 |
| dependency-history10k-k35-off | randomized | 41/120 | 34.2% [26.7, 43.3] | 0 / 0 | 0/1041 |
| dependency-history10k-k35-shuffle | clean | 106/120 | 88.3% [82.5, 93.3] | 0 / 0 | 383/503 |
| dependency-history10k-k35-shuffle | randomized | 42/120 | 35.0% [26.7, 44.2] | 0 / 0 | 918/1038 |

| A − B | Setting | Tasks excluded | Paired n | Difference [95% CI], pp | Exact McNemar p |
| --- | --- | --- | ---: | --- | ---: |
| dependency-history10k-k35-off − dependency-history10k-k35-shuffle | clean | none | 120 | -0.8 [-5.0, 2.5] | 1 |
| dependency-history10k-k35-off − dependency-history10k-k35-shuffle | randomized | none | 120 | -0.8 [-3.3, 1.7] | 1 |

1000 pooled paired task-seed bootstrap draws, seed20261017; task-stratified sensitivity intervals remain in JSON. Non-significance means no detected degradation, not proven non-inferiority. All statuses and denominators remain in episodes.csv.

```json
{
  "k": 35,
  "comparisons": [
    {
      "mode": "off",
      "setting": "clean",
      "versus_control": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.875,
        "b_success": 0.85,
        "delta": 0.025,
        "a_ci": [
          0.8083333333333333,
          0.925
        ],
        "b_ci": [
          0.7916666666666666,
          0.9083333333333333
        ],
        "delta_ci": [
          -0.041666666666666664,
          0.09166666666666666
        ],
        "wins": 10,
        "losses": 7,
        "mcnemar_exact_p": 0.629058837890625,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          -0.03333333333333344,
          0.08333333333333337
        ],
        "macro_delta": 0.025000000000000005,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "versus_history": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.875,
        "b_success": 0.8833333333333333,
        "delta": -0.008333333333333333,
        "a_ci": [
          0.8083333333333333,
          0.925
        ],
        "b_ci": [
          0.825,
          0.9333333333333333
        ],
        "delta_ci": [
          -0.025,
          0.0
        ],
        "wins": 0,
        "losses": 1,
        "mcnemar_exact_p": 1.0,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          -0.025000000000000022,
          0.0
        ],
        "macro_delta": -0.008333333333333323,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "warning": false
    },
    {
      "mode": "off",
      "setting": "randomized",
      "versus_control": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.3416666666666667,
        "b_success": 0.2916666666666667,
        "delta": 0.05,
        "a_ci": [
          0.26666666666666666,
          0.43333333333333335
        ],
        "b_ci": [
          0.21666666666666667,
          0.38333333333333336
        ],
        "delta_ci": [
          0.008333333333333333,
          0.09166666666666666
        ],
        "wins": 7,
        "losses": 1,
        "mcnemar_exact_p": 0.0703125,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          0.00833333333333336,
          0.09999999999999998
        ],
        "macro_delta": 0.05000000000000001,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "versus_history": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.3416666666666667,
        "b_success": 0.3333333333333333,
        "delta": 0.008333333333333333,
        "a_ci": [
          0.26666666666666666,
          0.43333333333333335
        ],
        "b_ci": [
          0.25,
          0.425
        ],
        "delta_ci": [
          -0.016666666666666666,
          0.041666666666666664
        ],
        "wins": 2,
        "losses": 1,
        "mcnemar_exact_p": 1.0,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          -0.01666666666666672,
          0.03333333333333338
        ],
        "macro_delta": 0.008333333333333323,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "warning": false
    },
    {
      "mode": "shuffle",
      "setting": "clean",
      "versus_control": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.8833333333333333,
        "b_success": 0.85,
        "delta": 0.03333333333333333,
        "a_ci": [
          0.8247916666666666,
          0.9333333333333333
        ],
        "b_ci": [
          0.7916666666666666,
          0.9083333333333333
        ],
        "delta_ci": [
          -0.041666666666666664,
          0.11666666666666667
        ],
        "wins": 12,
        "losses": 8,
        "mcnemar_exact_p": 0.5034446716308594,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          -0.033333333333333326,
          0.10000000000000009
        ],
        "macro_delta": 0.033333333333333326,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "versus_history": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.8833333333333333,
        "b_success": 0.8833333333333333,
        "delta": 0.0,
        "a_ci": [
          0.8247916666666666,
          0.9333333333333333
        ],
        "b_ci": [
          0.825,
          0.9333333333333333
        ],
        "delta_ci": [
          -0.03333333333333333,
          0.03333333333333333
        ],
        "wins": 2,
        "losses": 2,
        "mcnemar_exact_p": 1.0,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          -0.033333333333333326,
          0.033333333333333326
        ],
        "macro_delta": 0.0,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "warning": false
    },
    {
      "mode": "shuffle",
      "setting": "randomized",
      "versus_control": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.35,
        "b_success": 0.2916666666666667,
        "delta": 0.058333333333333334,
        "a_ci": [
          0.26666666666666666,
          0.44166666666666665
        ],
        "b_ci": [
          0.21666666666666667,
          0.38333333333333336
        ],
        "delta_ci": [
          0.016666666666666666,
          0.10833333333333334
        ],
        "wins": 8,
        "losses": 1,
        "mcnemar_exact_p": 0.0390625,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          0.016666666666666607,
          0.10833333333333334
        ],
        "macro_delta": 0.058333333333333355,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "versus_history": {
        "n": 120,
        "tasks": 6,
        "a_success": 0.35,
        "b_success": 0.3333333333333333,
        "delta": 0.016666666666666666,
        "a_ci": [
          0.26666666666666666,
          0.44166666666666665
        ],
        "b_ci": [
          0.25,
          0.425
        ],
        "delta_ci": [
          0.0,
          0.041666666666666664
        ],
        "wins": 2,
        "losses": 0,
        "mcnemar_exact_p": 0.5,
        "unpaired_a": 0,
        "unpaired_b": 0,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20261017,
        "bootstrap_unit": "pooled paired task-seed, matching legacy k-ablation",
        "stratified_delta_ci": [
          0.0,
          0.041666666666666685
        ],
        "macro_delta": 0.016666666666666673,
        "inference": "Exploratory paired estimate; not proof of non-inferiority"
      },
      "warning": false
    }
  ],
  "warning": false
}
```
