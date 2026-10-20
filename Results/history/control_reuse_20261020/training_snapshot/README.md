# Training progress snapshot

Clean-only, target trajectory memory from 8k → 10k versus reused existing baseline10k. Legacy control curves come from original TensorBoard events. Matching batch order/RNG is unverified; this is not an exactly paired stochastic continuation. This report does not estimate policy success rates.

![Curves](training_curves.png)

| Arm | Status | Step | Logged updates | Last ≤100 loss mean |
| --- | --- | ---: | ---: | ---: |
| history | training | 9725 | 1725 | 0.0150099 |
| control | complete | 10000 | 2000 | 0.0153676 |

Microbatch P95 values are averaged across ranks; they are not a global sample P95. Residual means include strict-bypass examples. Per-step CSV and training.json preserve the evidence.
