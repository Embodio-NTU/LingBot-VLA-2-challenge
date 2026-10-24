# S1 RoboTwin engineering evaluation

For the **new calibrated B300 run checkpoint100**, use
[CALIBRATED_CHECKPOINT100.md](CALIBRATED_CHECKPOINT100.md). Its exporter was
published without execution/validation at the user's request. It is a different
run from the historical checkpoints below.

For the current checkpoint-500 **GT-depth** teammate setup, use
[utilities/eval](../../utilities/eval/README.md). The instructions below describe
the separate historical step-15 **estimated-depth** experiment.

This wrapper evaluates the PrismWAM-port adapter with the frozen custom10500
LingBot prefix and the released PrismWAM-Star policy. The initial step-15 run is
a plumbing smoke test, not a policy-quality benchmark or competition submission.
It uses the native RoboTwin simulator and executor. No simulator depth or future
RGB is supplied to the policy.

The current runner requires one CUDA device with at least 72 GiB free VRAM.
It preserves the released precision and loads all inference modules on that
device. It does not implement multi-GPU partitioning, block offload or
quantization; a single 24 GiB card cannot run this configuration.

## Required deployment layout

Set `EVAL_ROOT` to an isolated evaluation directory containing:

- These evaluation scripts at its top level.
- `PrismWAMPort/`: checkpoint-pinned port sources. Snapshot verification checks
  all 19 recorded source hashes before loading.
- `PrismWAM/src/`: official PrismWAM source at
  `db87a67bc0e23c2572224078fdb67daab4a58f3d`.
- `reference/formal-10500-utils/`: the authorized custom LingBot deployment
  package, including its original source, tokenizer, preprocessing and config.
- `prefix10500/`: the verified 726-tensor custom10500 prefix export and manifest.
  Released official LingBot weights are not a substitute for this export.
- `snapshot/`: a complete immutable adapter-only evaluation snapshot, including
  completion marker, config, base and source checkpoint provenance.
- `weights/`: official assets in the repository/file layout of
  `frozen_assets.json`, including the exact VLA-v2-6b depth teacher checkpoint.
- `robotwin/`: RoboTwin commit `13c3c47ff4312dd62484bcd51be034af55c062d1`
  with its official simulator assets extracted into `assets/`.
- Isolated `env/` (policy) and `sim-env/` (simulator) virtual environments,
  `runtime-extra/`, and the verified staging receipts `frozen_verified.json`,
  `teacher_sim_verified.json`, `cpu_stage_verification.json`.

The Colab environment uses Python 3.10.22, PyTorch 2.9.1+cu130,
Transformers 4.57.3, SAPIEN 3.0.0b1, MPLib 0.2.1 and cuRobo v0.7.8.
FlashAttention 2.8.3.post2 and cuRobo were built for SM120. The policy environment
uses NumPy 2.2.6 and the simulator environment uses NumPy 1.26.4. Preserve the
separate environments; do not update an existing baseline environment in place.

## Run

```bash
bash "$EVAL_ROOT/run_colab_gpu_smoke.sh" \
  "$EVAL_ROOT" "$EVAL_ROOT/results/unique_smoke_run"
```

The runner checks the GPU and renderer, loads the frozen models and adapter,
then runs one bounded clean/seen `adjust_bottle` episode. The native limit is
400 actions. At most three seeded expert feasibility attempts are allowed;
these attempts and the selected seed are reported. This screening protocol is
not an official benchmark. The policy and simulator communicate over loopback
using non-pickled NumPy payloads with a size limit.

For an explicit randomized/unseen smoke test, start `serve_s1_eval.py` with a
new output directory and invoke `run_robotwin_smoke.py --config demo_randomized`.
Use a separate run directory and preserve the same weights and inference
contract. Runtime allocation, private asset restoration and release are owned
by the caller; these scripts do not allocate cloud GPUs.

## Inference contract and evidence

Three RGB cameras are ordered head, left wrist, right wrist. Each native action
adds one observation to an owned causal buffer. The model sees five history
frames at stride four; missing initial history repeats the first observation.
History, instruction context and visual/VAE caches reset between episodes.
RGB-only MoGe2 ViTB and LingBotDepth MDM ViTL use 1200 tokens and calibrated
intrinsics; depth is rounded through raw FP16 meters without an affine fit.

The model returns 32 absolute 14-dimensional future actions, beginning at the
next action, and executes the first 24 before replanning. It uses ten joint
depth/action denoising steps, three predicted depth latents, two RGB latents
and the released RGB prefill at timestep 1000. Released Star action statistics
remain fixed. Raw actions are saved; native RoboTwin gripper saturation is
counted, and nonfinite or out-of-limit arm commands fail explicitly.

`policy/policy_receipt.json` records strict adapter/frozen loading, actual unique
parameter storage, load time and CUDA memory peaks. Per-chunk records include
stage latency, CUDA allocated/reserved peaks, history indices and action ranges.
`clean_seen/rollout.json`, `episode.mp4`, raw action arrays and logs record the
simulator outcome. A successful model load alone is not end-to-end acceptance.

The initial adapter is step 15, SHA256
`6c68191bee580dfca30a27ea4531372291c0f5b5df02de7421438153333dad2d`.
The export's 202 FP32 adapter tensors were verified against the committed
training checkpoint's FP32 masters. Optimizer state is not needed for evaluation.

On the task-owned Colab G4 (RTX PRO6000 Blackwell, 95.59 GiB), strict full
loading and two native end-to-end `adjust_bottle` episodes passed: clean/seen
seed100001 (114 actions) and randomized/unseen seed100002 (111 actions).
Unique parameter storage was 57.21 GiB. The clean run peaked at 59.28 GiB
PyTorch allocated, 59.69 GiB reserved, and 66.21 GiB sampled whole-GPU memory.
Warm 32-action replans took about 2.62 seconds. These are engineering results
from the early step15 adapter, not general policy-quality evidence.

Blackwell rendering requires the isolated SAPIEN OIDN loader/libraries updated
from 2.0.1 to official OIDN 2.3.3. Keep native 32-spp ray tracing and denoising
settings. Generate native robot configs with
`"$EVAL_ROOT/sim-env/bin/python" script/update_embodiment_config_path.py`
from `$EVAL_ROOT/robotwin`. The policy environment also requires pydantic and its
annotated-types, pydantic-core and typing-inspection dependencies.

## Requested 20-episode experiment

`run_evaluation20.py` keeps the strict-loaded model resident, starts a fresh
native simulator process per episode, and explicitly resets history,
instruction context, visual and VAE caches for each connection. It preserves
20 requested slots, including failures, and never replaces a failed policy
rollout. Each slot permits at most three expert-feasibility seeds, recorded
in the receipt; this screening differs from an unscreened random-scene rate.
All videos, raw predicted actions, latency and memory measurements are saved.
The currently bounded 400-chunk server budget supports 20 episodes of a task
whose native limit is at most 480 actions (including selected `click_bell`).
Increase that explicit bound before using this controller for longer tasks.

The recorded random draw selected `click_bell` from the 50-task training list;
this experiment uses randomized environments and unseen instructions.
The complete draw, candidate list, checkpoint hash and 20 seeds are preserved
in `examples/click_bell_randomized20_step15.json`. Reproduce using:

```bash
"$EVAL_ROOT/env/bin/python" "$EVAL_ROOT/run_evaluation20.py" \
  --root "$EVAL_ROOT" --out "$EVAL_ROOT/results/unique_randomized20_run" \
  --selection /path/to/examples/click_bell_randomized20_step15.json
"$EVAL_ROOT/sim-env/bin/python" "$EVAL_ROOT/summarize_evaluation20.py" \
  "$EVAL_ROOT/results/unique_randomized20_run"
```

The verifier decodes every video, checks frame/action counts and all finite
32x14 action arrays, and reports successes/20 separately from valid completed
episodes, invalid environments and runtime errors. No simulator labels enter
the policy; only native success checks are used for scoring.


The user subsequently requested ten randomized/unseen episodes each for
`hanging_mug` and `open_microwave`. `run_task_series.py` consumes
`examples/hanging_mug10_open_microwave10_step15.json`, retaining one model
across both tasks and scoring them separately. It preserves the native limits
of 900 and 1500 actions, respectively, and an explicit 1010-chunk upper bound.
These longer tasks allow up to ten expert feasibility seeds within each
predeclared 100-seed block. Rejected expert scenes are recorded; failed policy
rollouts are never replaced. `verify_task_series.py` validates the resulting
videos/actions and calculates per-task confidence intervals. The runtime must
remain within the user's allocation deadline; scripts do not extend it.

```bash
"$EVAL_ROOT/env/bin/python" "$EVAL_ROOT/run_task_series.py" \
  --root "$EVAL_ROOT" --out "$EVAL_ROOT/results/unique_followup_run" \
  --selection /path/to/examples/hanging_mug10_open_microwave10_step15.json
"$EVAL_ROOT/sim-env/bin/python" "$EVAL_ROOT/verify_task_series.py" \
  "$EVAL_ROOT/results/unique_followup_run"
```


The requested randomized/unseen batches completed: click_bell16/20,
hanging_mug6/10, open_microwave2/10. See the hash-pinned
[completed report](../../Results/evaluation/prism-s1-step15-colab-20261022/README.md).
`run_task_series_recovery.py` and `run_robotwin_smoke_recovery.py` preserve the
single unexecuted microwave slot recovery; they catch only the recorded native
expert-precheck `target_pose cannot be None for move action.` assertion before
policy connection. They do not retry policy failures. The original raw failure
remains in the final archive. `verify_microwave_combined.py` checks the nine
original completed trials plus that recovery as ten unique task slots.
`benchmark_transfers.py` is the bounded1.316 GB same-file test with fixed revision
and hashes; it refuses to run until both policy controllers finish cleanup.
