# Single-file compact V3 inference

`lingbot_prism_single_segment_v1` stores the compact trained tensors and all
required compact-package text metadata in **one safetensors file**. The frozen
base remains an explicit, hash-bound local dependency. This is not the large
standalone frozen-base merge, an archive, a tar slice, or an exact-resume pack.

The default exporter requires an existing `--precision masters` compact package
and preserves every FP32 tensor byte. It never converts BF16 back to masters,
quantizes, or casts during export. `--preserve-forward` explicitly permits an
existing BF16/FP32 forward package and retains its original bytes unchanged.
Model construction still uses the training forward dtypes, as the existing
compact loader does. Optimizer/RNG state is excluded; FP32 storage alone does
not make the result training-resumable.

## Local commands for an authorized, unrestricted source

```bash
# SOURCE is an existing complete compact masters directory, not raw .pt shards.
# Creating it from raw shards remains the existing segment_checkpoint exporter.
python3 -B PrismWAMPort/evaluation/single_compact_file.py export \
  --source "$SOURCE" --out "$NEW_FILE.safetensors" \
  --expected-run-id "$RUN_ID" --expected-step "$STEP"

python3 -B PrismWAMPort/evaluation/single_compact_file.py verify \
  --checkpoint "$NEW_FILE.safetensors" \
  --expected-run-id "$RUN_ID" --expected-step "$STEP"

# Compatible PyTorch/safetensors/model dependencies are required for construction.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B PrismWAMPort/evaluation/full_policy.py \
  "$NEW_FILE.safetensors" --frozen-base "$FROZEN_BASE" \
  --expected-run-id "$RUN_ID" --expected-step "$STEP" --report "$RESULTS/cpu.json"

python3 -B PrismWAMPort/evaluation/segment_eval_kit.py create \
  --compact "$NEW_FILE.safetensors" --frozen-base "$FROZEN_BASE" --out "$NEW_KIT" \
  --expected-run-id "$RUN_ID" --expected-step "$STEP"
```

The kit's `cpu-load` and `serve` commands accept the single file through the same
`--compact` argument. Existing compact directories and older kit descriptors
remain supported. The kit binds the entire single-file SHA256, embedded original
manifest SHA256, run/step and frozen-base manifest digest. GPU service/rollout
commands remain subject to separate resource authorization; depth is explicitly
GT and online calibrated prediction is still unavailable.

## Schema and integrity

The safetensors header contains two string metadata entries: `format` and
`bundle_json`. The latter embeds the original compact manifest/completion,
required provenance/config/index JSON, the three pinned runtime source files,
and the original safetensors tensor header. Tensor names, shapes, dtypes,
offsets and payload bytes are retained. No Python pickle or arbitrary object
deserialization is involved.

Verification checks exact asset inventory and hashes, pinned runtime source
hashes, required config, the saved gain/anchor schedule, segment layout, external
base digest, tensor inventory/shapes/dtypes/offsets/finiteness, per-tensor SHA256,
and reconstruction of the original weights-file SHA256. The final file SHA256
is returned separately to avoid a self-referential embedded hash. Treat hashes
as integrity checks and authenticate the expected digest through a trusted path.

Only two existing pure schedule functions are evaluated after their source file
matches the pinned SHA256; no model-module top-level code runs in the codec.
The production loader additionally reuses the existing full V3 lineage,
767-tensor inventory, base, architecture and frozen-weight validation. Embedded
runtime text is materialized in a private temporary directory and must pass the
existing source allowlist before import. The policy retains that directory for
its lifetime. Weights are read directly from the single file, not extracted to
another model file. Original-machine paths are not used as weight locators.

The writer streams tensors with bounded buffers, checks free space, and strictly
reloads the temporary output before no-clobber publication. Existing files are
never overwritten or removed. Default FP32 tensor payload is about17.88GB for
the current V3 architecture; explicitly preserved forward payload is about8.94GB.
Embedded metadata adds a few MB. No real single-file checkpoint size or timing
has been measured in this implementation task.

## Validation scope

Tests use synthetic, unflagged local tensor bytes and the repository's pinned
runtime source/config only. They cover FP32 bit/value equality, explicit forward
storage, metadata/gain/layout/base failures, corruption, unknown executable
source, partial files, and kit identity/backward compatibility. The local test
environment uses an isolated NumPy2.2.6/safetensors0.8.0 installation: the official
reader verifies synthetic FP32 arrays bit-for-bit and accepts forward BF16
headers/shapes. PyTorch production model reconstruction, real-checkpoint
conversion and GPU inference remain **unperformed**. No restricted checkpoint payload was accessed, and no
uploader, training run, Drive artifact or publication was changed.

```bash
cd PrismWAMPort/evaluation
python3 -B -m unittest -v test_single_compact_file test_segment_eval_kit
```

This format is for authorized unrestricted content. A format change does not
resolve or authorize bypassing a provider's content restriction.
