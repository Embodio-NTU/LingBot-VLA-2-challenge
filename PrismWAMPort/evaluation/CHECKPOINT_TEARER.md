# Tear a full-VLM resume checkpoint down to inference weights

`checkpoint_tearer.py` turns a **completed `vlm_full_action_sharded_v1`** checkpoint
into one **8.93 GB BF16 `model.safetensors`** plus about 1–2 MB of metadata.
The 53.6 GB input contains FP32 masters and Adam state; this output contains only
721 active VLM tensors (4,466,656,768 parameters). It is **inference-only and not
standalone**. Keep the whole small output directory, including `COMPLETE.json`.
Do not delete the source resume checkpoint.

Frozen Star/Wan, action expert, text/vision encoders, VAEs, parent500 bridge,
five inactive original prefix tensors, tokenizers/configs and normalization are
**not duplicated**. Reuse those exact dependencies. This differs from
[the 59.7 GB standalone full package](FULL_CHECKPOINT.md).
The original source/config/calibration/parent hashes and frozen asset index are
retained. Historical paths in provenance are records, not automatic lookup paths.

## Export on CPU

Use the same compatible policy Python as the existing evaluation tooling. Set
local paths to the immutable run, pinned training source, original prefix and
calibration receipt. Never point at `latest` or a partial/rolling checkpoint.
Milestone600 is the first delivery target for run below.

```bash
git checkout feature/full-inference-eval-20261024
EVAL=PrismWAMPort/evaluation
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python "$EVAL/checkpoint_tearer.py" \
  --run-root /path/to/full-vlm-formal-run \
  --training-source /path/to/pinned-training-source/PrismWAMPort \
  --prefix /path/to/original/prefix10500 \
  --calibration-receipt /path/to/original/completion.json \
  --expected-run-id 05b1d7974e7040dbaddcd2f6d424d6fb \
  --expected-training-commit bdaf4e449bbe6c808a35341e6a4605706ae754b1 \
  --step 600 --out /large-disk/torn-vlm600 --materialize
```

Omit `--materialize` for input validation and a disk/size plan. The run root must
include `base.json`, `bridge_parent500.pt` and the complete checkpoint directory.
The script reuses the full exporter's checkpoint/shard checks, reads CPU mmaps
one shard at a time, casts one named master at a time, and streams safetensors.
It validates all committed input hashes, keys, shapes, FP32-master finiteness,
BF16 finiteness and independent bit-for-bit reconstruction against every master
cast to BF16. It rechecks the source checkpoint after export and commits the
new output atomically. No Adam/RNG tensors are written; no GPU is used.
FP32→BF16 is the actual training forward cast, not extra quantization.

## Fast teammate path: reuse a verified full parent500 once

If you already have the full **adapter run e754… / step500** package, the updated
loader uses a virtual union: replace its 721 active VLM tensors with this small
export and retain its frozen tensors/assets. It does **not** write another
59.7 GB file. Future trained checkpoints need only the new approximately8.93GB
payload. This reduces checkpoint transfer/storage, not the complete policy's
GPU memory requirement. The loader rejects adapter100, old-run700, another parent bridge, and
incomplete or corrupt small packages.

```bash
TORN=/path/to/torn-vlm600
BASE=/path/to/full-e754-step500-package
# CPU architecture + preprocessing verification first (not GPU inference).
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python "$EVAL/full_policy.py" "$TORN" \
  --frozen-base "$BASE" \
  --expected-run-id 05b1d7974e7040dbaddcd2f6d424d6fb --expected-step 600 \
  --report /new/path/tear600-cpu.json

# Only on an explicitly allocated compatible evaluation GPU.
python "$EVAL/serve_full_policy.py" --checkpoint "$TORN" --frozen-base "$BASE" \
  --expected-run-id 05b1d7974e7040dbaddcd2f6d424d6fb --expected-step 600 \
  --depth-mode gt --out /new/path/tear600-policy --port 18716 --max-chunks 1
```

Use `run_robotwin_full.py` from [FULL_CHECKPOINT.md](FULL_CHECKPOINT.md) for a
bounded explicit-seed episode; it performs no expert collection or filtering.
`smoke_full_policy.py` also accepts `--frozen-base`. GT depth is explicit;
calibrated predicted depth remains blocked pending camera-pose integration.
Never retry a policy failure until success or relabel simulator errors.

## Already have the original frozen assets instead?

You do not need a standalone full package merely to replace a loaded VLM.
For an **already verified** existing policy using the exact frozen files in
`frozen_assets.json`, formal10500 tokenizer/configs/normalization, and the
**calibrated parent500 bridge**, call:

```python
from checkpoint_tearer import TornCheckpoint
small = TornCheckpoint(TORN,
    expected_run_id='05b1d7974e7040dbaddcd2f6d424d6fb', expected_step=600)
receipt = small.load_into_existing(policy.prefix, policy.adapter)
policy.reset()
```

This checks every parent bridge tensor and the full retained prefix inventory,
including inactive-prefix hashes, before replacing trained tensors. It clears
cached visual embeddings. The caller must separately verify its other frozen
components and preprocessing against the supplied manifests; this API cannot
inspect components it was not given. A checkpoint100 policy cannot be upgraded
by replacing only its VLM: it also needs the correct parent500 bridge. Use the
existing [calibrated adapter exporter](CALIBRATED_CHECKPOINT100.md) with
`--step 500` and a new output path to obtain that small adapter snapshot from
the calibrated adapter run. Reuse the same original frozen assets; downloading
the 59.7 GB standalone package is optional for this existing-policy route.
The standard `--frozen-base` route verifies the whole dependency package itself.

CPU reconstruction/architecture checks are not GPU kernel, action parity or
RoboTwin success verification. Keep model files and private provenance out of Git.
Tests: `python -m unittest -v test_checkpoint_tearer test_full_checkpoint` from
this evaluation directory.
