# `s1_config_port_v3.json` — segment_residual_v3 on one 8x B300 node

Stage 3 of the port. Reads as a continuation of `s1_config_port_v2.json`, not as
a fresh run: it is launched with `--init-from` pointing at a `s1_regraft.py
--target segment_residual_v3` payload built from the v2 run's final checkpoint.

Not for contest submission.

## What changes relative to v2

| field | v2 | v3 | why |
| --- | --- | --- | --- |
| `topology` | `convex_replace_v2` | `segment_residual_v3` | adds the per-segment residual on the shared projection |
| `segment_rank` | — | `8` | 4 segments x 1280 x (2 + 2x8) = 92,160 params, 1/35.6 of the projection |
| `prefix_trainable` | — | `true` | the 4.47e9-parameter LingBot prefix joins the optimizer |
| `prefix_lr_scale` | — | `0.1` | VLM peak LR 1e-5 against the adapter's 1e-4 |
| `prefix_weight_decay` | — | `0.0` | decay-to-zero is the wrong prior for pretrained weights |
| `gate_initial` | — | `0.9` | v2 ended with its ramp complete; v3 must start there |
| `gate_ramp_updates` | `150` | `1` | there is nothing left to ramp |
| `anchor_action_final` | — | `0.1` | see below |
| `anchor_hold_updates` | — | `150` | full anchor weight for the first quarter |
| `checkpoint_every` | `5` (default) | `25` | `state.pt` is ~54GB, not 342MB |
| `accumulation` | `32` | `128` | descriptive only: world 8 x 128 = the fixed 1024 global batch. The elastic optimizer cancels this divisor exactly, so it changes no arithmetic. |

Unchanged and deliberately so: `lambda_depth 0.0` (rule-forced — no GT depth, so
the teacher-depth flow term is off and the depth stream is unsupervised),
`lambda_action 1.0`, `anchor_depth 0.5`, `gate_offset 0.1`, the augmentation
ramp, and the LR cycle shape.

## Why the function is identical at update 0

Three things have to line up for that claim to hold, and all three are checked
rather than asserted:

1. `residual.up` and `residual.shift` are zero at init and `residual.scale` is
   zero before the `1 +` offset, so `segment_residual` returns its input
   bit-for-bit (`test_s1_port.py`).
2. The v2 -> v3 regraft drops nothing — the projection and all 40 gates transfer
   bitwise (`test_s1_regraft.py`).
3. `gate_initial == gate_target == 0.9`, so the scheduled replacement fraction at
   update 0 is where v2 left it rather than 0.

Without (3) the first update would evaluate pure-CLIP Star, which is a different
model from the one being continued.

## Why the action anchor now decays and the depth anchor does not

With the prefix frozen, "reproduce original Star's action velocity through a
forced-open VLM port" was unreachable for 3.3e6 adapter parameters, so
`anchor_action = 0.5` acted purely as a trust region. With 4.47e9 prefix
parameters free the target becomes reachable, and the cheapest way to reach it is
for the VLM to make its 286-token payload behave like the CLIP features Star was
built on — i.e. a constant anchor now pays the VLM to discard exactly the
language grounding this port was opened for. So it is held at full weight through
the first 150 updates and then cosine-decayed to a 0.1 floor.

`anchor_depth` is held flat at 0.5 for the opposite reason: with
`lambda_depth = 0` it is the *only* constraint on the depth world model, which is
the most load-bearing branch measured (`depth_zero` = 16.75x seed jitter) and the
one whose image port is being replaced. The step900 regression collapsed under
`lambda_depth = 0, anchor_depth = 0`.

## Tripwire to read, not just the losses

`s1_monitor.instruction_probe` re-runs only the VLM prefix on another task's
instruction, with Star's own frozen T5 context still carrying the true one. The
reported `swapped_instruction_action_loss_delta` must stay clearly positive. A
value decaying toward zero while `action_loss` improves is the anchor winning and
the language grounding being discarded — a failure that is silent in
`star_action_deviation_mean` and in `paired_vlm_loss_deltas`.

## Preconditions

- **Devices:** 8 x B300 (288 GiB HBM3e), one node. Budget per rank at
  `microbatch 1`: 71.4 GiB measured forward/backward peak + 8.9 (bf16 prefix
  grads) + 17.9 (FP32 masters) + 17.9 (FP32 master grads) + 35.8 (Adam m/v)
  ~= 152 GiB. `s1_train.py` refuses `prefix_trainable` for this reason; use
  `s1_elastic_train.py`.
- **Disk:** ~540 GB peak for the checkpoint store under the existing `prune()`
  policy (54 GB per committed `state.pt`).
- **Host RAM:** >= 128 GB. The export reads ~18 GB of prefix masters, and
  `verify_snapshot --committed` holds the 54 GB `state.pt` alongside them.
- **Wall clock:** world 8 x 128 samples/rank at the measured ~2.0 s/sample/rank
  is ~256 s/update, so 600 updates is ~43 h. Benchmark one microbatch on the
  real node before committing; stopping early is allowed at any multiple of
  `checkpoint_every`.
- **Pre-flight, not yet done:** `s1_elastic_train.py` sets
  `torch.use_deterministic_algorithms(True)`. The frozen prefix never ran a
  backward, so some Qwen3-VL backward kernels may have no deterministic
  implementation. Run one microbatch forward+backward on the node first.

## Do not deploy this over a live v2 run

`CheckpointStore.set_base` hashes every `s1_*.py` into the run's immutable base,
so adding or editing any of them makes an in-flight v2 run unresumable. Stage v3
to a separate deployment directory while the v2 run is active.
