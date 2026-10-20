# Training progress snapshot

Clean-only, original full 8k checkpoint → 10k, target trajectory memory versus matched continuation. This report does not estimate policy success rates.

![Curves](training_curves.png)

| Arm | Status | Step | Logged updates | Last ≤100 loss mean |
| --- | --- | ---: | ---: | ---: |
| history | training | 9013 | 1013 | 0.0153670 |
| control | training | 9016 | 1016 | 0.0154060 |

Microbatch P95 values are averaged across ranks; they are not a global sample P95. Residual means include strict-bypass examples. Per-step CSV and training.json preserve the evidence.
