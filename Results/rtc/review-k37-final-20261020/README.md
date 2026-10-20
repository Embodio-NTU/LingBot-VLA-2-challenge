# RTC progress report

Complete: True. Episodes: 480.

| Checkpoint / setting / condition | Success | 95% CI | Valid / invalid / runtime |
| --- | ---: | --- | --- |
| 8k/clean/combined_k37 | 88.33% | 82.50% / 93.33% | 120 / 0 / 0 |
| 8k/clean/original_k37 | 84.17% | 78.33% / 90.00% | 120 / 0 / 0 |
| 8k/randomized/combined_k37 | 31.67% | 25.00% / 38.33% | 120 / 0 / 0 |
| 8k/randomized/original_k37 | 30.00% | 22.50% / 36.67% | 120 / 0 / 0 |
| all_checkpoints/clean/combined_k37 | 88.33% | 82.50% / 93.33% | 120 / 0 / 0 |
| all_checkpoints/clean/original_k37 | 84.17% | 78.33% / 90.00% | 120 / 0 / 0 |
| all_checkpoints/randomized/combined_k37 | 31.67% | 25.00% / 38.33% | 120 / 0 / 0 |
| all_checkpoints/randomized/original_k37 | 30.00% | 22.50% / 36.67% | 120 / 0 / 0 |

Paired differences, exact McNemar, exclusions and numerical summaries are in report.json. Each episode appears once in episodes.csv.

Exploratory paired seeds. Clean CI overlapping zero means no degradation detected, not noninferiority. GPU hours are episode sums, excluding idle/server startup.
