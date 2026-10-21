# Paired exploratory evaluation

Target trajectory memory; BF16 vision FA2 / action eager; fixed-order MoE; H50, flow10; synchronous execution with no smoothing or fusion.
Clean-only training. These paired, expert-prefiltered runs are not the official 10,000-episode evaluation.

| Group | Setting | Success / valid | Rate [95% CI] | Invalid / runtime error | History inference use |
| --- | --- | ---: | --- | ---: | ---: |
| D-control10k-k35-normal | clean | 425/500 | 85.0% [81.8, 88.2] | 0 / 0 | 0/3997 |
| D-control10k-k35-normal | randomized | 177/500 | 35.4% [31.4, 39.4] | 0 / 0 | 0/7044 |
| D-history10k-k35-normal | clean | 433/500 | 86.6% [83.6, 89.4] | 0 / 0 | 3325/3825 |
| D-history10k-k35-normal | randomized | 159/500 | 31.8% [28.0, 35.6] | 0 / 0 | 6729/7229 |
| D-original8k-k35-normal | clean | 436/500 | 87.2% [84.2, 90.0] | 0 / 0 | 0/3902 |
| D-original8k-k35-normal | randomized | 177/500 | 35.4% [31.4, 39.4] | 0 / 0 | 0/6932 |

| A − B | Setting | Tasks excluded | Paired n | Difference [95% CI], pp | Exact McNemar p |
| --- | --- | --- | ---: | --- | ---: |
| D-control10k-k35-normal − D-history10k-k35-normal | clean | none | 500 | -1.6 [-4.6, 1.2] | 0.33175 |
| D-control10k-k35-normal − D-history10k-k35-normal | clean | C six | 440 | -2.3 [-5.2, 0.7] | 0.18392 |
| D-control10k-k35-normal − D-history10k-k35-normal | randomized | none | 500 | +3.6 [0.4, 6.6] | 0.047393 |
| D-control10k-k35-normal − D-history10k-k35-normal | randomized | C six | 440 | +4.1 [0.5, 7.7] | 0.044371 |
| D-control10k-k35-normal − D-original8k-k35-normal | clean | none | 500 | -2.2 [-5.2, 0.6] | 0.16898 |
| D-control10k-k35-normal − D-original8k-k35-normal | clean | C six | 440 | -2.0 [-5.0, 0.9] | 0.24296 |
| D-control10k-k35-normal − D-original8k-k35-normal | randomized | none | 500 | +0.0 [-3.4, 3.0] | 1 |
| D-control10k-k35-normal − D-original8k-k35-normal | randomized | C six | 440 | +0.0 [-3.6, 3.4] | 1 |
| D-history10k-k35-normal − D-original8k-k35-normal | clean | none | 500 | -0.6 [-3.6, 2.2] | 0.78771 |
| D-history10k-k35-normal − D-original8k-k35-normal | clean | C six | 440 | +0.2 [-3.0, 3.2] | 1 |
| D-history10k-k35-normal − D-original8k-k35-normal | randomized | none | 500 | -3.6 [-6.8, -0.4] | 0.041391 |
| D-history10k-k35-normal − D-original8k-k35-normal | randomized | C six | 440 | -4.1 [-7.7, -0.7] | 0.035583 |

1000 pooled paired task-seed bootstrap draws, seed20261017; task-stratified sensitivity intervals remain in JSON. Non-significance means no detected degradation, not proven non-inferiority. All statuses and denominators remain in episodes.csv.

Reused evidence: 774 previously completed valid episodes + 226 frozen missing-episode fills. prior valid regardless of success; fill every prior timeout/unexecuted case; no best-of selection. Prior valid rows terminated under 1200s; fill uses 7200s infrastructure ceiling. Official action limit, policy and success rules are unchanged. Original result bytes and paths are retained and reverified.
