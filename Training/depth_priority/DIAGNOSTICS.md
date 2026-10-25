# 17000 -> 19000 depth-weight comparison

The A/B profiles resume the complete V7 control 17000 checkpoint, including the
optimizer, scheduler, dataloader cursor and saved random states. Both run 2000
updates and save full DCP at 17500, 18000, 18500 and 19000. The additional
`action_rgb_cut` experiment is disabled.

| Arm | Current depth | Future depth | Ramp |
| --- | --- | --- | --- |
| A | 0.004 -> 0.015 | 0.004 -> 0.025 | Linear, global step 17000..17500 |
| B | 0.004 -> 0.030 | 0.004 -> 0.040 | Linear, global step 17000..17500 |

The model retains its base loss factors of 0.004. Training adds the difference
between the scheduled and base weights. DINO, action and router losses retain
the existing recipe. The scheduler horizon remains 50000.

## Fixed-input probes

`diagnostic_interval: 500` captures rank 0's first resumed microbatch, its clean
teacher pixels and frozen teacher targets before the first optimizer update.
The snapshot is detached, consumes no training RNG, and is never overwritten.
`watch_diagnostics.py` runs in a separate process on a separate GPU, reads only
completed checkpoints, and computes the 17000 baseline followed by the four
500-step checkpoints. It never pauses or controls training. Errors are saved as
`*.failed.json`; a failed probe does not skip later checkpoints.

Eight appearance-corrupted samples are selected from the fixed snapshot. If
there are fewer than eight, the actual count is reported; identity pairs are
excluded. Both arms must have matching input tensor fingerprints. The pixels,
frame order, flow noise and flow time remain fixed across all probe runs.

The clean reference has the same geometric transform as the augmented image.
This measures appearance invariance without conflating geometric misalignment.
Both passes disable state/token/history corruption and use identical language,
actions, state and flow inputs. The actual training augmentation is unchanged.

`diagnostics/depth_query_cosine` averages cosine similarity over the VLM output
of each current depth query, before the depth prediction head. The report also
contains future-query and depth-head-output similarities. These are not a task
success score or, by themselves, proof against representation collapse.

## Gradient ratios

The worker loads FP32 weights with BF16 autocast, without FSDP or an optimizer.
Only parameters in the final four VLM language layers and the two depth-query
embeddings require gradients. `autograd.grad` computes action and scheduled
current-plus-future depth gradients on exactly the same augmented examples.
DINO and regularization terms are excluded from the depth numerator.

For each group the reported norm is the L2 norm of the mean gradient over the
fixed examples, before clipping. It is not an average of per-example ratios.
The report contains each VLM layer, the aggregate VLM tail, current query and
future query separately. Zero action gradient gives `null` ratio with an
explicit flag, rather than an artificially large finite number. The requested
0.3--1.0 band is a reference for interpretation, not an automatic training gate.

Results: JSON per checkpoint and TensorBoard under each arm's diagnostic result
directory. Training loss scalars remain in the training output's `runs/`.

```bash
PYTHONPATH=Training:$PWD python -m unittest \
  Training.depth_priority.test_depth_priority \
  Training.depth_priority.test_diagnostics
```
