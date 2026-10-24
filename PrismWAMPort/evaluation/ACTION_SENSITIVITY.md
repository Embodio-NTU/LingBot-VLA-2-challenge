# Checkpoint600 action sensitivity: protocol preparation

The runner applies the user-supplied hook semantics to **new saved fixtures**.
The teammate's original script and 20 observations are unavailable, so this is
`comparable_not_identical`, not a numerical reproduction of the step100 table.
There is no simulator rollout, expert collection, success scoring or retry loop.

Use the torn checkpoint600 VLM overlay and exact frozen parent500 base through
`full_policy.load_policy`. The default simulator path remains explicit GT depth.
The offline sensitivity path additionally accepts `cached_calibrated_fixture`:
it consumes recorded teacher-depth estimates and existing per-view scales,
labels their provenance, and does **not** implement online calibrated prediction.
See [the checkpoint handoff](CHECKPOINT_TEARER.md) for export/load details.

## Verified token structure

The packaged LingBot `embed_prefix` concatenates camera image blocks first,
then language, current task queries, and future task queries. The pinned config
uses vision boundaries, 72 language positions and eight queries per task group.
For the policy's asserted 286-token input:

| Positions (half-open) | Meaning |
| --- | --- |
| `[0,198)` | Three image blocks: 64 patches + start/end tokens per camera |
| `[198,270)` | 72 language positions, including any masked padding |
| `[270,278)` | Eight current queries, with configured depth/video sharing |
| `[278,286)` | Eight future queries, with configured depth/video sharing |

Thus “patch198” includes six boundary tokens; it is not 198 visual patches.
Runtime instrumentation must assert the grid, boundaries, masks and segment
lengths before using these spans. It must not reinterpret masked padding as
valid language. Post-VLM hidden states are contextualized: a token group is not
an isolated semantic channel.

## Protocol and scope

`action_sensitivity_hooks.py` installs both hooks for the identity control.
The `payload_*` variants narrow the existing Boolean padding mask; they retain
the payload values. No all-false mask is allowed. VLM-off saves, zeros and finally
restores all 40 theta parameters; effective gates are `0.5*tanh(theta)` and are
recorded before testing.

T5-empty replaces the first 128 text positions and their masks with the normal
prompt template formatted with an empty task. The appended proprio token at
position128 remains unchanged. RGB prefill retains the true prompt: this tests
**direct depth/action T5**, not all text influence. `clip_off` sets
`depth_clip_keep=false`, disabling only the depth cross-attention CLIP
contribution. It preserves the CLIP encoder output and RGB conditioning.

Depth-zero and depth-noise replace the three future depth latents at each of
10 denoising calls; current `depth_condition` remains unchanged. Noise is
standard normal, generated on the depth device in its dtype with seed
`trial_seed + zero_based_call_index`. This generator detail is explicit because
the original script is unavailable. The 2×2 true/empty text and VLM-on/off
comparison consists of baseline, VLM-off, T5-empty and T5-empty+VLM-off.

Every fixture runs seeds1000000 and1000001. Its jitter is RMS between its two
unpatched baseline chunks. Each condition's fixture RMS is the mean of its two
same-seed paired RMS values against the respective unpatched baselines. Table
RMS is the mean across20 fixtures. **Global xjitter = table RMS / mean of the20
fixture jitters**; never average normalized fixture ratios. The count threshold
is an explicit CLI choice; for this new protocol use `per_fixture_jitter` and
count each fixture whose mean paired RMS is at least its own jitter. Retain the
raw values so a global-threshold count can also be recomputed. Zero jitter gives
an undefined ratio and separate defined-denominator count, without an epsilon.

Use all32 temporal positions and the12 arm-joint columns `0..5,7..12`. Columns6
and13 are grippers, not radians. Save complete32×14 action chunks without
clipping, and disclose this metric choice when comparing a table of unknown
column coverage. All RMS arithmetic uses float64 after model denormalization.

All40 unpatched-versus-identity cases must be bitwise identical before any
meaningful ablations start. There are480 forwards:40 unpatched plus440 patched.
A failure stops the run and preserves outputs and an incremental error report.
No failed fixture is replaced, and no policy failure is retried until success.

## Freeze existing observations on CPU

`prepare_sensitivity_fixtures.py` selects the first20 lexicographic task names
from an existing validation split, the lowest episode number for each task,
and recorded frame0. It writes the selection before reading observations,
checks source RGB/instruction/depth/scale hashes, then writes20 NPZ observations
and a completion marker. It uses the existing RGB decoder without a simulator.
The actual prepared set contains **20 clean tasks, no randomized fixtures**, and
cached calibrated teacher depth, **not rendered GT depth**. History repeats
frame0 according to the unchanged policy's initial-history padding. This set
is not the teammate's10-task clean/randomized set and is not an unseen-task test.

```sh
CUDA_VISIBLE_DEVICES='' python prepare_sensitivity_fixtures.py \
  --dataset-manifest "$DATASET_MANIFEST" \
  --expected-manifest-sha256 "$DATASET_SHA256" \
  --decoder-module "$PINNED_RGB_DECODER" --robotwin "$ROBOTWIN" \
  --out "$NEW_FIXTURE_DIR"
CUDA_VISIBLE_DEVICES='' python run_action_sensitivity.py \
  --fixtures "$NEW_FIXTURE_DIR/fixtures.json" --validate-fixtures-only
```

Fixture manifests use `action_sensitivity_fixtures_v1` with `depth_mode`,
`comparison`, `provenance` and20 records containing `id`, `path`, `sha256`,
`task`, `configuration`, episode/frame identities and prompts. NPZ files have
`rgb`, `intrinsics`, `state`, Unicode scalar `instruction`, and metric `depth_m`.
No pickle loading is allowed for fixtures. Training sidecars are CPU-mapped
using `torch.load(weights_only=True)` only during preparation.

## Run after the training owner's safe GPU handoff

One GPU with at least72GiB free is required. Do not stop the trainer from this
runner. Obtain the owner's confirmed checkpoint-safe handoff first; use the
exact UUID handed off. A shell parent holds the same lock throughout the GPU
child's lifetime, including idle gaps, and releases only after child exit:

```sh
(
  exec 9>"/data/jiarui/experiments/$GPU_UUID.lock"
  flock -n 9 || exit 1
  CUDA_VISIBLE_DEVICES="$GPU_UUID" python -u run_action_sensitivity.py \
    --fixtures "$NEW_FIXTURE_DIR/fixtures.json" \
    --checkpoint "$TORN600" --frozen-base "$FULL_PARENT500" \
    --code-manifest "$PUBLISHED_CODE_MANIFEST" \
    --out "$NEW_RESULTS_DIR" --gpu-uuid "$GPU_UUID" --lock-fd 9 \
    --action-columns 0 1 2 3 4 5 7 8 9 10 11 12 \
    --count-threshold per_fixture_jitter
)
```

The runner checks the inherited lock inode, exclusive lock, GPU visibility and
absence of other compute processes before loading. It strictly verifies the
checkpoint600 and frozen parent500 hashes, derives the live token layout,
records effective gates, actual GPU/software, load/forward timings, peak VRAM,
source hashes and every raw action. Atomic `measurements.json` is updated after
each forward and in `finally`; `summary.json` exists only after complete checks.
The single-worker command remains supported. The requested eight-GPU execution uses the coordinator below.
The code manifest contains `commit` and a `files` mapping of SHA256 for the
eight Python files listed in the runner's `code_names`. Generate it from the
published Git snapshot; the runner checks its own files against that mapping
before allocating CUDA. This also supports an extracted checkout without `.git`.

Recompute the report on CPU:

```sh
python summarize_action_sensitivity.py "$NEW_RESULTS_DIR/measurements.json" \
  --out "$NEW_RESULTS_DIR/recomputed_summary.json"
CUDA_VISIBLE_DEVICES='' python -m unittest -v \
  test_action_sensitivity test_action_sensitivity_hooks
```

The reporter rejects missing/duplicate fixtures, wrong seeds, changed arrays,
nonfinite values, action dtype/shape mismatch, non-identical seams and recorded
policy/infrastructure errors as a complete table. Synthetic unit tests are not
policy results. Model and fixture identity is retained in every report.

Sensitivity is not task success and does not prove beneficial dependence.
The heuristic bands below1×,1–2× and at least2× jitter are not statistical tests.
Depth sensitivity with an action-only training loss is not evidence of a useful
world model. Expert attempts=0 and policy episodes=0 for this offline experiment;
simulator failure counts do not apply because no simulator is launched.

## Eight-GPU execution

After the owner confirms all eight UUIDs are released, run:

```sh
python -u run_sensitivity_shards.py \
  --fixtures "$NEW_FIXTURE_DIR/fixtures.json" \
  --checkpoint "$TORN600" --frozen-base "$FULL_PARENT500" \
  --code-manifest "$PUBLISHED_CODE_MANIFEST" --out "$NEW_RESULTS_DIR" \
  --gpu-uuids "$UUID0" "$UUID1" "$UUID2" "$UUID3" "$UUID4" "$UUID5" "$UUID6" "$UUID7"
```

The coordinator acquires all eight UUID locks, rechecks that no compute process
occupies them, and launches one persistent model per GPU. Shard i owns exactly
`fixtures[i::8]`: the first four shards have three fixtures, the others two.
A global barrier verifies all40 bitwise identity cases and matching identities,
layouts, code and fixture hashes before any shard runs meaningful ablations.
The coordinator terminates only its own workers on a failure, retains partial
reports, and never retries. It holds every lock until every child has exited.

The merger refuses failed/incomplete shards, duplicate or missing fixtures,
wrong steps/runs/hashes/layouts/gates, repeated GPUs, and bad seam coverage. It
recomputes all metrics from the480 raw action files across20 fixtures; it never
averages shard ratios. `COMPLETE.json` is written only after strict merge.
`coordinator.json` records child exits and lock release even on failure.
