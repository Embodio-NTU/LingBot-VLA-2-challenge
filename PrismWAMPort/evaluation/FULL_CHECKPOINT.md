# Full inference checkpoint

For a small trained-VLM-only export from a full-VLM resumable checkpoint, use
[checkpoint_tearer](CHECKPOINT_TEARER.md). It reuses frozen dependencies and is
not the standalone package described below.

`export_full_checkpoint.py` merges actual inference tensors into one
`model.safetensors`. The companion directory contains hashed configs,
tokenizers, preprocessing statistics, exact local source modules and provenance.
Move the **whole directory**. The weights file alone is insufficient for tokenization
and model construction. No original machine weight paths or downloads are used
by the full loader. Historical absolute paths remain in unmodified provenance
and unused training configuration fields, not as runtime weight dependencies.

This is inference-only: no optimizer, sampler or RNG tensors are copied.
No weights or private artifacts belong in GitHub. Export is CPU-only and defaults
to a validated size plan; `--materialize` writes a new directory atomically.
Existing checkpoints, source trees and outputs are never overwritten.

## Supported inputs and integration contract

1. `s1_elastic_v1`: calibrated adapter run
   `e75461d2d31c40319099263b3a7d6586`, source
   `cd2bc12c8a438a9db5781b8f8ed6428619e8e521`. Select an explicit committed
   step, including100 or500. `base.json`, checkpoint owner/manifest/completion,
   **all** committed files, source hashes and calibration receipt must agree.
   The exporter checks202FP32 master tensors, update boundary and global cursor.
   It casts to the exact inference dtypes: BF16 projections/KV, FP32 scalar gates.
   Old-run700 is rejected even if its shape matches.
2. `vlm_full_action_sharded_v1`: the training owner's documented new schema,
   with `vlm_full_action_after500_v1` run policy, formal purpose, demonstration
   action loss only, parent calibrated500 and frozen bridge. A caller must supply
   its **new run UUID and exact training commit**. The exporter verifies
   `bridge_parent500.pt` against `bridge_parent500_sha256`, parent identity,
   `state.pt` registry, checkpoint completion and every optimizer/RNG shard hash.
   It reads only named FP32 masters from `optim_<rank>.pt`; the disjoint union
   must exactly match all4,466,656,768 active retained prefix parameters.
   Names are `prefix.flow.*`, matched against the pinned726-tensor prefix
   manifest; `flow.input_perturbation.*` remains from the frozen original prefix.
   Runtime masters are cast toBF16, as in training. Adam and RNG are discarded.
   Unknown schemas, partial shards, synthetic/validation runs and alternate
   parent checkpoints fail closed. This is schema support, not proof of a
   real full-VLM checkpoint export or numerical policy parity.

Training coordination: preserve the documented registry and names, immutable
`base.json`/bridge hash, original calibration receipt, parent manifest identity,
and source/dependency hashes. Announce a new schema version if any changes.
The exporter does not guess a generic Hugging Face conversion or silently
accept a different checkpoint layout.

## Contents, sharing and storage

The full package includes Star/Wan RGB+depth experts and action expert, proprio
encoder, LingBot language+vision prefix, bridge, T5, CLIP **vision** encoder,
RGB/depth VAEs including depth latent statistics, and action mean/std tensors.
Only the known Star RGB/depth block alias is deduplicated. The loader reconstructs
the same shared block objects and checks strict keys/shapes/dtypes. Equal-valued
independent parameters are not deduplicated. The unused CLIP text tower and
excluded original LingBot action/teacher heads are not inference dependencies.

GT mode does not use MoGe/MDM. Those depth teachers are not included, and this
version explicitly refuses calibrated predicted-depth evaluation. Camera-pose
metadata integration is required before that path can be supported faithfully.
GT depth is labeled `simulator_ground_truth`; no training calibration scale is
applied to GT measurements.

The adapter500 preflight measured4,378tensors and59,709,815,755tensor bytes
(55.61GiB), plus about53MB of companion assets. The safetensors header adds
less than1MB. The final free-space guard adds5% or1GiB, whichever is larger.
Export uses read-only CPU mmaps, one input checkpoint at a time, sequential
writes and8MiB validation/hash chunks. OS file-backed page residency can rise
to the size of a mapped input; this is not an all-tensors concatenation or a
second full anonymous-memory copy. A failed pending directory is preserved
for diagnosis; it is never accepted without a valid completion marker.

## Export and strict CPU reload

Use the existing compatible policy Python environment (reference: Python3.10,
PyTorch2.9.1+cu130, Transformers4.57.3 and matching torchvision/FlashAttention).
CPU verification does not call CUDA, but imports the exact model implementation
and therefore needs its installed dependencies. Do not update shared environments.
The CPU architecture check skips an unused training-ops aggregate initializer
and temporarily exempts Transformers' GPU-availability probe **only during meta
construction**. It retains the configured FlashAttention2 backend and runs no
forward. The real GPU loader keeps the original dispatch checks; CPU success
does not validate FlashAttention kernels.

```bash
REPO=/path/to/isolated/LingBot-VLA-2-challenge
PY=/path/to/existing-policy-env/bin/python
ASSETS=/path/to/existing/frozen-assets-root
RUN=/path/to/new-calibrated-run
TRAINING_SOURCE=/path/to/original/PrismWAMPort
OUT=/large-disk/full_e754_step500
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2

# Omit --materialize for size/integrity preflight only.
"$PY" "$REPO/PrismWAMPort/evaluation/export_full_checkpoint.py" \
  --run-root "$RUN" --step 500 \
  --training-source "$TRAINING_SOURCE" --assets-root "$ASSETS" \
  --prefix "$ASSETS/weights/prefix_drive_verified/prefix10500" \
  --calibration-receipt /path/to/original/completion.json \
  --expected-run-id e75461d2d31c40319099263b3a7d6586 \
  --expected-training-commit cd2bc12c8a438a9db5781b8f8ed6428619e8e521 \
  --out "$OUT" --materialize

"$PY" "$REPO/PrismWAMPort/evaluation/full_policy.py" "$OUT" \
  --expected-run-id e75461d2d31c40319099263b3a7d6586 \
  --expected-step 500 --report /path/outside/package/cpu_reload500.json
```

For100 change only the explicit step/output. For the new VLM stage use its own
run root, training source, run ID, commit and committed global step. The loader
checks the package's full-file and per-tensor checksums, finiteness, provenance,
strict model inventories, explicit exclusions and shared-block identity.
`PASS_CPU_STRICT_ARCHITECTURE_RELOAD` does **not** mean GPU prediction or RoboTwin
evaluation has passed. Store reports outside the immutable package.

## Policy server and one RoboTwin episode

For an authorized Drive transfer produced with `lingbot_full_transport_v1`,
stage the weights and companion archive onto CPU-runtime local disk first.
The helper reads an already mounted Drive directory, requires the upload
completion marker and independently supplied expected hashes, checks free disk,
copies and hashes weights in one pass, safely extracts companion files, and
verifies the exact package inventory. It never changes Drive files or requests
authorization. A failed pending directory is retained; the destination appears
only after successful validation. Keep transport metadata outside the resulting
inference package.

```bash
python stage_full_from_drive.py \
  --source /path/to/mounted/completed-transport-folder \
  --out /local/disk/full-checkpoint \
  --expected-weights-sha256 EXPECTED_WEIGHTS_SHA256 \
  --expected-manifest-sha256 EXPECTED_PACKAGE_MANIFEST_SHA256
```

`PASS_CPU_STAGED_HASHES_NOT_MODEL_RELOAD` verifies transfer integrity only.
Install compatible runtime dependencies and run the strict CPU model reload
before allocating GPU. The staging helper's standard-library tests run with
`python -m unittest -v test_stage_full_from_drive`.

Use an explicitly authorized GPU allocation. For the current validation task,
use Google Colab G4 and keep training GPUs untouched. Prepare dependencies and
private weights on CPU/Drive before allocating GPU, and release idle or blocked
GPU runtimes. Do not substitute a different GPU, purchase credits, or launch a
full multi-task campaign. The total test budget remains at most four GPUs.

The historical resident policy guard requires one GPU with at least 72 GiB free;
this is a conservative existing guard, not a measured full-checkpoint peak.
Inspect actual hardware and free VRAM before loading. The simulator also needs
rendering support. A new Drive access grant requires exact user consent at the
permission prompt. CPU reload success does not verify GPU kernels or rollouts.

`smoke_full_policy.py` performs exactly one deterministic synthetic RGB/depth
forward on one explicitly named GPU. It records hardware, load timing, peak
allocated memory, finite action shape, and any error without retrying. Synthetic
depth is labeled separately from simulator GT. This checks model execution;
it does not count as a RoboTwin episode, establish calibration parity, or measure
task success. Prepare and verify the checkpoint and dependencies on CPU first.

```bash
CUDA_VISIBLE_DEVICES=ALLOCATED_GPU "$PY" \
  "$REPO/PrismWAMPort/evaluation/smoke_full_policy.py" \
  --checkpoint "$OUT" --expected-run-id e75461d2d31c40319099263b3a7d6586 \
  --expected-step 500 --expected-gpu-name 'EXACT_VERIFIED_GPU_NAME' \
  --out /new/synthetic-smoke-directory
```

When changing Colab runtime hardware, preserve CPU-prepared artifacts first:
the UI warns that the current session may be terminated. Do not assume that
local `/content` files survive or allocate a GPU for dependency compilation.

```bash
# Explicitly allocated device only, after resource coordination.
CUDA_VISIBLE_DEVICES=ALLOCATED_GPU "$PY" \
  "$REPO/PrismWAMPort/evaluation/serve_full_policy.py" \
  --checkpoint "$OUT" --expected-run-id e75461d2d31c40319099263b3a7d6586 \
  --expected-step 500 --depth-mode gt --device cuda:0 \
  --out /new/policy-receipt-directory --port 18716 --max-chunks 100

# Separate prepared RoboTwin environment; wait for POLICY_READY.
CUDA_VISIBLE_DEVICES=ALLOCATED_SIM_GPU "$SIM_PY" "$REPO/PrismWAMPort/evaluation/run_robotwin_full.py" \
  --robotwin /path/to/pinned/robotwin --out /new/episode-directory \
  --task adjust_bottle --config demo_clean --seed 100001 \
  --scene-id operator-defined-scene-label \
  --instruction 'EXPLICIT_VALID_TASK_INSTRUCTION' --depth-mode gt --port 18716
```

The instruction is an explicit input because the historical generation path
depends on expert execution. Select it independently of policy outcomes.
The runner never calls `play_once`, never collects or prefilters with an expert,
never changes a failing seed, and never retries a failed policy episode. It
records the initiated policy episode before setup, its seed, configuration,
operator scene label, initial observation hash, actions, chunks, outcome and
separate policy/infrastructure errors. Native child-process crashes are retained
as infrastructure failures with unresolved policy outcome. Bounded truncation
is distinct from a completed failure or success.

The quoted quota is five **initiated expert attempts per defined scene**;
retries count even with different seeds. This tool initiates zero expert attempts,
so policy testing continues independently of exhausted expert quotas. Official
scene scope and simulator-crash accounting are unresolved; the operator label
is not represented as an official scene definition. This one-episode engineering
entry point is not the official10,000-episode benchmark and produces no official
contest success-rate claim.

## CPU tests

```bash
cd "$REPO/PrismWAMPort/evaluation"
CUDA_VISIBLE_DEVICES= "$PY" -m unittest -v test_full_checkpoint
```

Tests cover streaming safetensors, BF16/scalar/bool values, finite checks, key
drift, independent equal weights, strict module loading, wrong run/step,
missing/corrupt shards, unsafe paths, insufficient disk, extra training files,
and policy-vs-simulator error classification. Real full-VLM export, GPU forward,
and simulator rollout remain separate gates.
