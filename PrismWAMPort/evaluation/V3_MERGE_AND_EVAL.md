# V3 standalone merge and compact evaluation kit

Architecture: `f93bb658ceb4e342f510e113f382779f0e29918c`,
formal run `27d32e535ff94e5a961cc5d0bfed3520`.
These tools extend the compact exporter from `2e5d417` and reuse its strict
loader. They do not change policy arithmetic, saved gain, learned gate offsets,
segment residuals, query layout, calibration, or action normalization.

## Choose the storage layout

| Layout | Weights | Dependencies |
| --- | ---: | --- |
| Compact V3 | 8,940,173,232 bytes for the measured forward export | One local immutable full base, cached once |
| Standalone V3 | 59,658,122,131 bytes for the measured step5 inventory | Packaged non-tensor assets; no external weights |
| Evaluation kit | Small Python code + README + identity manifest | Compact V3 and cached base; compatible environment and simulator installed separately |

The standalone format is `lingbot_prism_segment_standalone_v1`. It contains one
`model.safetensors` with **4,222 tensors**, including all 767 trained VLM/bridge
tensors. Its 59,657,571,275 tensor bytes replace 721 active prefix tensors and
remove the entire 202-tensor legacy bridge before inserting the 46-tensor V3
bridge. Frozen Star/Wan/action expert, T5, CLIP, both VAEs, inactive prefix state
and normalization remain exact. Only the recorded shared RGB/depth block alias
is deduplicated; independent equal-valued parameters remain separate.

Companion files under `base/` and `segment/` include model configs, tokenizers,
pinned runtime source, calibration and original provenance, totaling about
56 MB before the new top-level manifest. Keep these directories next to the
weights file. Their embedded original manifests are provenance records; neither
directory contains another weights file. Recorded historical audit paths are
not opened during loading. This package has no optimizer or RNG and is **not
training-resumable**. Code/dependency installation is still required; standalone
weights do not mean a bundled Python/CUDA environment.

The required cached base manifest is
`e7341433e5803024862260a52f072d3ab6af6b0e142bb712ac1bbc9f118b2ea3`.
No implicit download, base substitution, partial checkpoint, or wrong-run
fallback is allowed. For FP32 compact exports, first export with
`segment_checkpoint.py --precision forward`; the standalone merger deliberately
requires the already-verified actual forward dtypes.

## CPU merge

Set `COMPACT`, `FROZEN_BASE`, `OUT`, `RUN_ID`, and `STEP` to explicit local paths
and the intended formal checkpoint identity. Run from the repository root:

```bash
# Metadata/header validation and disk estimate; does not scan the large weights.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B PrismWAMPort/evaluation/merge_segment_checkpoint.py \
  --compact "$COMPACT" --frozen-base "$FROZEN_BASE" --out "$OUT" \
  --expected-run-id "$RUN_ID" --expected-step "$STEP"

# Materialize once, using new output storage. Limit combined streaming read/write
# traffic to 128 MiB/s and use idle I/O priority on a shared training host.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 nice -n 10 ionice -c 3 \
  python -B PrismWAMPort/evaluation/merge_segment_checkpoint.py \
  --compact "$COMPACT" --frozen-base "$FROZEN_BASE" --out "$OUT" \
  --expected-run-id "$RUN_ID" --expected-step "$STEP" \
  --materialize --io-mib-per-second 128
```

The plan requires about 62.7 GB free, including margin. Materialization reads
only selected source tensor ranges, in 8 MiB chunks, checks finiteness and exact
SHA256 against the source manifests, then makes one sequential strict reload
pass. Unused old bridge/active-prefix bytes are not read. At 128 MiB/s the pacing
floor is about 22 minutes for approximately 179 GB combined read/write traffic;
idle I/O priority can take longer. No source is modified, no existing output is
overwritten, and `COMPLETE.json` is written last. A failed output is unsealed;
choose a new directory after diagnosing the failure.

Standalone CPU architecture reload uses the same policy loader with no base:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B PrismWAMPort/evaluation/full_policy.py \
  "$OUT" --expected-run-id "$RUN_ID" --expected-step "$STEP" \
  --report "$RESULTS/standalone_cpu.json"
```

The ordinary compact loader remains available:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B PrismWAMPort/evaluation/full_policy.py \
  "$COMPACT" --frozen-base "$FROZEN_BASE" \
  --expected-run-id "$RUN_ID" --expected-step "$STEP" \
  --report "$RESULTS/compact_cpu.json"
```

## Small evaluation kit

Create a relocatable code package bound to one exact compact checkpoint. It
copies neither model weights nor environments and stores no local machine paths:

```bash
CUDA_VISIBLE_DEVICES='' python -B PrismWAMPort/evaluation/segment_eval_kit.py create \
  --compact "$COMPACT" --frozen-base "$FROZEN_BASE" --out "$KIT" \
  --expected-run-id "$RUN_ID" --expected-step "$STEP"

# Works outside the source checkout; keep reports outside the immutable kit.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B "$KIT/segment_eval_kit.py" cpu-load \
  --compact "$COMPACT" --frozen-base "$FROZEN_BASE" -- --report "$RESULTS/cpu.json"
```

The kit also includes the merger and standalone loader. Outside the checkout,
replace `PrismWAMPort/evaluation/` in those commands with `"$KIT/"`. Compact
export from training shards still uses the repository's training transport and
exporter; the small kit does not contain those training tools.

Kit creation verifies metadata/assets/header identity, not all tensor bytes.
Loading verifies the large tensors before constructing a policy. The kit hashes
its complete code inventory and rejects changed files, checkpoint identity or
base identity. `kit.json` is the fetch/identity manifest: fetch the matching
compact package, the cached base once, and this small kit. A full standalone
checkpoint is optional and is not a second required download. The kit is a
loading/evaluation package, not a fixture dataset or a simulator distribution.

## Bounded GPU / RoboTwin entry points

No GPU is allocated by merge, kit creation or the CPU commands. GPU validation
requires separate allocation/coordination. Use one GPU with at least 72 GiB free
VRAM for the existing loader guard; real V3 peak usage and latency still need
measurement. The validated CPU environment is Python3.10, Torch2.9.1+cu130,
Transformers4.57.3, matching torchvision/safetensors and the existing compatible
attention/CuRobo dependencies. Compiled SM120 wheels are not portable to other
architectures; use the appropriate official/source build for the target GPU.
Do not update shared training environments.

After allocation, start the compact policy service from the kit:

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -B "$KIT/segment_eval_kit.py" serve \
  --compact "$COMPACT" --frozen-base "$FROZEN_BASE" -- \
  --out "$RESULTS/policy" --port 18716 --max-chunks 1
```

For standalone storage use `serve_full_policy.py --checkpoint "$OUT"` with
the same expected run/step, `--depth-mode gt`, output and bound; omit
`--frozen-base`. In a separate simulator environment, after `POLICY_READY`:

```bash
python -B "$KIT/run_robotwin_full.py" --robotwin "$ROBOTWIN" \
  --task "$TASK" --config demo_clean --seed 100000 --scene-id "$SCENE_ID" \
  --instruction "$INSTRUCTION" --depth-mode gt --port 18716 \
  --max-actions 1 --execute-chunk 1 --out "$RESULTS/episode"
```

Supply the existing RoboTwin2 source, SAPIEN/CuRobo-compatible simulator
environment, task YAML, Aloha-AgileX robot files, meshes and task assets. These
are not included or fetched by this kit. Do not use an expert-based prepare-only
runner to generate fixtures. The command runs one bounded policy episode with
zero expert attempts, no feasibility filtering, retries, or seed substitution.
Policy errors, infrastructure errors and episode/expert counts remain separate.
The contest limit is five expert initiation attempts per defined scene; scene
scope/crash handling are unresolved, and this tool performs no expert collection.

Depth is explicitly simulator **GT depth**. Online calibrated predicted depth
still needs camera-pose integration and is rejected. Cached calibrated teacher
fixtures, if used separately, must retain that label. CPU reload is not a finite
action forward or simulator result; sensitivity is not a task-success score.

## Runtime transition provenance

The microbatch execution fix published at `3e29496` leaves adapter, prefix and
schedule source hashes unchanged. The immutable original training commit stays
`6ded3eb`; post-transition exports additionally retain the saved execution plan,
candidate source hashes, acceptance/parent hashes and source runtime hash in
`execution_provenance`. The loader validates that the recorded changes affect
only the approved execution/test modules. It does not open original-machine
audit paths or relabel the run origin as the later execution commit. Saved gain
and segment layout are always restored; no terminal gain is substituted.
