# v3 microbatch execution transition

The v3 training path can batch the trainable LingBot prefix while propagating gradients through the frozen downstream policy. The previous single-sample path was connected; the previous multi-sample helper incorrectly enclosed prefix encoding in `no_grad`. The fix makes prefix gradient mode follow the outer context and whether the prefix is trainable. Validation still runs without gradients.

Finite-gradient checks cover every gradient on every microbatch. CUDA flags are combined before one host synchronization; a nonfinite gradient still prevents the optimizer update.

## Sample accounting and reproducibility

The global batch remains exactly 1024 real examples. At eight ranks with microbatch 6, each rank processes 21 batches of 6 and a final batch of 2. At four ranks it processes 42 batches of 6 and a final batch of 4. Gradient accumulation is weighted by actual sample count. There is no padding or change to the global sample cursor, per-example RNG, targets, objective, LR schedule, or optimizer semantics.

BF16 batching can change downstream attention arithmetic and reduction order. Bit-exact gradients across different batch sizes are not required. Acceptance checks target/noise/timestep/mask equality, connected gradients, finite updates, gradient direction and norm, and frozen-weight invariance.

## Measured acceptance

On B300, a fixed 32-example diagnostic segment included the real student/reference forward and backward path with optimizer/master buffers resident. Each shape used a warmup followed by two measured iterations.

| Microbatch | Seconds / 32 examples | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|
| 1, original checks | 50.065 | 141.84 | 154.63 |
| 1, combined checks | 49.685 | 141.82 | 153.71 |
| 2 | 30.155 | 159.25 | 167.11 |
| 4 | 23.554 | 194.73 | 208.67 |
| 6 | 20.486 | 230.19 | 237.50 |
| 7 | 20.246 | 247.94 | 258.17 |
| 8 | CUDA OOM | — | — |

Microbatch 6 was selected. Microbatch 7 completed this test but offered only about 1% more throughput with substantially less memory headroom. These measurements are workload-specific, not a universal capacity guarantee.

Four-rank acceptance completed five real updates at global batch 1024, with a median of 158.065 seconds/update and peak allocated/reserved memory of 230.386/249.805 GiB. The larger reserved figure includes allocator history. All 767 trainable tensors had connected gradients, including all 721 active prefix tensors. Frozen-weight digests were unchanged.

The resulting full local checkpoint was hash-verified, then restored on three ranks with nonempty Adam state. Replay verified masters, moments, sampler state, deterministic repeated loss/targets/gradients, and frozen invariance, without optimizer updates. Test updates stayed in an isolated acceptance directory and were not promoted into production.

The eight-rank production resume then completed five updates at global batch 1024: 86.66 seconds for the first update, followed by 80.66, 80.54, 80.85 and 80.49 seconds (slowest-rank timings). The warmed median was 80.60 seconds versus a pre-transition rank-0 median of 194.50 seconds, approximately 2.41x throughput. Peak allocated/reserved memory across production ranks was 230.386/250.234 GiB. Update timing excludes checkpoint and validation overhead.

## Strict same-run resume

An execution transition is supplied with `--resume --execution-plan <local-plan.json>` to `s1_supervisor.py`. The plan is local metadata, not a new model initialization. `s1_execution.py` binds it to the original run/base/policy, original source, candidate source hashes, parent checkpoint manifest, and acceptance receipt. It permits only the tested execution change and keeps the scientific configuration immutable. Checkpoints record the execution plan for subsequent strict resume.

Keep the original source, parent provenance receipt, execution plan and acceptance receipt available. Never edit immutable run metadata to bypass a mismatch. Do not substitute an acceptance checkpoint for the production parent. The trainer records effective microbatch, actual per-rank microbatch sizes, accumulation count and plan hash in each update row; the immutable original configuration may retain the earlier nominal microbatch.

Full local checkpoints contain model masters, Adam state, sampler and RNG state and are resumable. Compact inference exports omit optimizer/RNG state and are not full training-resume artifacts. This execution change does not enable whole-checkpoint remote uploads.
