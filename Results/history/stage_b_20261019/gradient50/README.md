# Training progress snapshot

Clean-only, original full 8k checkpoint → 10k, target trajectory memory versus matched continuation. This report does not estimate policy success rates.

![Curves](training_curves.png)

| Arm | Status | Step | Logged updates | Last ≤100 loss mean |
| --- | --- | ---: | ---: | ---: |
| history | training | 8053 | 53 | 0.0161688 |
| control | training | 8048 | 48 | 0.0161644 |

Microbatch P95 values are averaged across ranks; they are not a global sample P95. Residual means include strict-bypass examples. Per-step CSV and training.json preserve the evidence.
