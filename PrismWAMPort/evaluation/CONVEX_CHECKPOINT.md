# Convex replacement v2 inference

The supported architecture is `convex_replace_v2`, training source
`499eda35cc059c37112e97ae9b44844d5254fa6d`, architecture base
`3fdee339bf517cc491117b4a688be5642e298723`. Its split resume schema is
`port_v2_split_resume_v1`. This exporter produces
`lingbot_prism_convex_inference_v1`: one small `model.safetensors` plus hashed
configuration, provenance and two pinned runtime source files. Optimizer,
sampler and rank RNG tensors are excluded. This is **not a training resume pack**.

There are 42 inference tensors: BF16 projection weight/bias and 40 FP32 scalar
gate offsets. Their payload is 6,556,320 bytes; the measured safetensors file is
6,559,256 bytes. Full resume step5 is approximately 43.5 MB. No delta chain or
quantization is used: each tensor equals its FP32 training master cast to the
actual forward dtype.

The loader combines this overlay in memory with the existing full parent500
package, whose manifest SHA256 is
`e7341433e5803024862260a52f072d3ab6af6b0e142bb712ac1bbc9f118b2ea3`.
Keep that approximately 59.7 GB base **once**. It contains the original frozen
prefix10500, Star/Wan/action expert, text/vision encoders, VAEs, normalization,
tokenizers and runtime assets. The v2 loader does not load its legacy bridge.
The trained full-VLM600 overlay belongs to a different experiment and is not
a dependency. No weights are fetched or resolved from historical machine paths.
Original source metadata can retain audit paths; these are never opened by the
inference loader.

## Saved gain is model state

Each layer uses `g = clamp(saved_gain + gate_offset * tanh(layer.gate), 0, 1)`
and `text + (1-g)*CLIP + g*VLM`. The two image contexts use the same frozen KV
weights, and VLM RMS matching respects its current mask. No old KV LoRA exists.
At the checkpoint boundary the saved gain describes the next update/evaluation
position. For the current ramp: step5 is **0.03**, step100 is **0.6**, and step150
onwards is **0.9**. Never replace an early saved gain with the terminal gain.

## CPU export and strict reload

Use a completed, stable checkpoint whose sibling `base.json` and `owner.json`
are available. A rolling checkpoint can disappear during retention; have its
owner pin a verified copy or use a permanent milestone. The exporter checks
all resume payload hashes, including optimizer/RNG files, before safe
`weights_only=True` deserialization of adapter/runtime/optimizer. It checks
Adam mapping and update boundaries, but never unpickles RNG. Missing, partial,
wrong-run, wrong-step, nonfinite and schema-mismatched inputs are rejected.

Set local paths explicitly; the examples do not assume the original server:

```bash
export PYTHONPATH="$PWD/PrismWAMPort:$PWD/PrismWAMPort/evaluation${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=''
python PrismWAMPort/evaluation/convex_checkpoint.py \
  --checkpoint "$PINNED_RUN/checkpoint_00000005" \
  --frozen-base "$FROZEN_BASE" \
  --expected-run-id 3ce2917da08e4796a0cea9ba693bdb2e --expected-step 5 \
  --out "$OUTPUT/convex_step5" --identity-out "$OUTPUT/step5_identity.json"

python PrismWAMPort/evaluation/full_policy.py "$OUTPUT/convex_step5" \
  --frozen-base "$FROZEN_BASE" \
  --expected-run-id 3ce2917da08e4796a0cea9ba693bdb2e --expected-step 5 \
  --report "$OUTPUT/step5_cpu_reload.json"
```

The exporter checks available disk before creating output and refuses to
overwrite. It verifies the large frozen file using bounded streaming scans;
the small adapter fits in CPU memory. CPU architecture reload constructs the
entire model and needs approximately 70–100 GB of host memory. A successful
reload verifies keys, shapes, dtypes, sharing and saved state, **not GPU forward
parity or task success**. Use the compatible existing Python3.10/PyTorch2.9.1+cu130
runtime described in `FULL_CHECKPOINT.md`; attention kernels must support the
actual GPU. No shared environment is changed by these commands.

## RoboTwin, after GPU allocation is coordinated

The existing service and simulator entry points automatically dispatch this
schema. The policy currently requires at least 72 GiB free GPU memory. One B300
is sufficient for the planned bounded validation; actual v2 peak usage and
latency require measurement. Select only a handed-off GPU and hold its
cooperative UUID lock for the whole run.

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" python PrismWAMPort/evaluation/serve_full_policy.py \
  --checkpoint "$OUTPUT/convex_step5" --frozen-base "$FROZEN_BASE" \
  --expected-run-id 3ce2917da08e4796a0cea9ba693bdb2e --expected-step 5 \
  --depth-mode gt --device cuda:0 --out "$OUTPUT/policy_smoke" --max-chunks 1

# In the existing compatible RoboTwin environment, while the service is ready:
python PrismWAMPort/evaluation/run_robotwin_full.py \
  --robotwin "$ROBOTWIN" --task adjust_bottle --config demo_clean \
  --seed 100000 --scene-id explicit-bounded-smoke --instruction "$INSTRUCTION" \
  --depth-mode gt --max-actions 1 --out "$OUTPUT/simulator_smoke"
```

The simulator source must be `13c3c47ff4312dd62484bcd51be034af55c062d1`, with
its task, robot, camera, planning and asset dependencies installed separately.
They are not weights in this package. No new expert collection, expert precheck,
seed filtering or automatic policy retry is performed. Logs distinguish expert
attempts (always zero), policy episode initiations, policy errors and
infrastructure errors. The five-initiation expert quota does not authorize any
collection here. GT depth is explicit. Calibrated online predicted depth remains
blocked on camera-pose integration; cached calibrated teacher fixtures are a
separate offline sensitivity mode and must not be described as simulator GT.

## Matching sensitivity protocol

Reuse `run_action_sensitivity.py` with `--identity-json step5_identity.json`.
It uses 20 fixed hashed observations, two seeds 1000000/1000001, 40 unpatched
baselines and 440 patched forwards. Freeze fixtures before inference; never
generate them through expert `prepare-only`. Existing clean teacher-depth
fixtures are comparable experiments, not a replication of missing teammate
fixtures. The live 286-token partition is asserted, never silently substituted.

The eleven conditions retain the prior semantics with these explicit v2 changes:

* `vlm_off(gain=0,gates=0)` zeros scheduled gain **and** all learned offsets,
  restoring the full CLIP port; both are restored even on exceptions.
* Narrow payload masks also affect v2 masked RMS matching.
* `clip_off` zeros only the direct depth CLIP contribution before the convex
  mix; the VLM term remains `g*VLM`. RGB prefill and CLIP encoding stay unchanged.
* T5-empty edits only direct depth/action text, preserves proprio, and leaves
  true-prompt RGB prefill intact. Depth edits affect three future latents only.

Both hooks must be bitwise unchanged in all identity cases before meaningful
ablations. RMS uses the full 32-step chunk and twelve radian arm columns,
excluding grippers. The global ratio is mean paired condition RMS divided by
mean of twenty measured two-seed jitters. Counts use each fixture's own jitter
when `--count-threshold per_fixture_jitter` is selected. No averaged normalized
fixture ratios, reused historical jitter or task-success claim is permitted.

```bash
# Generate a code manifest from the exact published checkout, outside the pack.
python - "$OUTPUT/eval_code.json" <<'PY'
import json, pathlib, subprocess, sys
from run_action_sensitivity import CODE_NAMES, digest
root = pathlib.Path('PrismWAMPort/evaluation')
result = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
              files={name:digest(root/name) for name in CODE_NAMES})
with open(sys.argv[1], 'x') as f: json.dump(result, f, indent=2)
PY

# Only after the training owner confirms GPU handoff:
exec 9>"$GPU_LOCK_DIRECTORY/$GPU_UUID.lock"
flock -n 9
CUDA_VISIBLE_DEVICES="$GPU_UUID" python PrismWAMPort/evaluation/run_action_sensitivity.py \
  --checkpoint "$OUTPUT/convex_step5" --frozen-base "$FROZEN_BASE" \
  --identity-json "$OUTPUT/step5_identity.json" --code-manifest "$OUTPUT/eval_code.json" \
  --fixtures "$FIXTURE_MANIFEST" --out "$OUTPUT/sensitivity_step5" \
  --gpu-uuid "$GPU_UUID" --lock-fd 9 \
  --action-columns 0 1 2 3 4 5 7 8 9 10 11 12 --count-threshold per_fixture_jitter
exec 9>&-
```

The current worker checks the lock under `/data/jiarui/experiments`; set
`GPU_LOCK_DIRECTORY` to that cooperative lock directory on B300. Eight-shard
coordinator support takes the same `--identity-json` and rejects mixed identities,
layouts, duplicate fixtures or incomplete shards. One GPU is the default resource
request; eight require separate coordination. Reports quantify sensitivity only,
not success or beneficial dependence.
