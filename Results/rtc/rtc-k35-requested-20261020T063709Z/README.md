# RTC progress report

Complete: True. Episodes: 720.

| Checkpoint / setting / condition | Success | 95% CI | Valid / invalid / runtime |
| --- | ---: | --- | --- |
| 8k/clean/combined_k35 | 84.17% | 78.33% / 90.00% | 120 / 0 / 0 |
| 8k/clean/original_k35 | 84.17% | 77.50% / 90.00% | 120 / 0 / 0 |
| 8k/clean/rtc_k35_b10_a1_d0 | 84.17% | 78.33% / 90.00% | 120 / 0 / 0 |
| 8k/randomized/combined_k35 | 31.67% | 25.00% / 37.52% | 120 / 0 / 0 |
| 8k/randomized/original_k35 | 27.50% | 21.67% / 34.17% | 120 / 0 / 0 |
| 8k/randomized/rtc_k35_b10_a1_d0 | 30.83% | 24.17% / 37.50% | 120 / 0 / 0 |
| all_checkpoints/clean/combined_k35 | 84.17% | 78.33% / 90.00% | 120 / 0 / 0 |
| all_checkpoints/clean/original_k35 | 84.17% | 77.50% / 90.00% | 120 / 0 / 0 |
| all_checkpoints/clean/rtc_k35_b10_a1_d0 | 84.17% | 78.33% / 90.00% | 120 / 0 / 0 |
| all_checkpoints/randomized/combined_k35 | 31.67% | 25.00% / 37.52% | 120 / 0 / 0 |
| all_checkpoints/randomized/original_k35 | 27.50% | 21.67% / 34.17% | 120 / 0 / 0 |
| all_checkpoints/randomized/rtc_k35_b10_a1_d0 | 30.83% | 24.17% / 37.50% | 120 / 0 / 0 |

Paired differences, exact McNemar, exclusions and numerical summaries are in report.json. Each episode appears once in episodes.csv.

Exploratory paired seeds. Clean CI overlapping zero means no degradation detected, not noninferiority. GPU hours are episode sums, excluding idle/server startup.
