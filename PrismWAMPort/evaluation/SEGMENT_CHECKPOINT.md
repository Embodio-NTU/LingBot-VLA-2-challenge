# f93bb65 / segment residual v3 inference

This evaluation path matches architecture
`f93bb658ceb4e342f510e113f382779f0e29918c` and training core
`6ded3eb1d34eadcf41d822ebccbda815c0639e25`. Read the training contract in
[`b300_port_v3.md`](../docs/b300_port_v3.md).

For a one-file standalone weights merge and the small relocatable evaluation
kit, see [V3_MERGE_AND_EVAL.md](V3_MERGE_AND_EVAL.md). The compact-plus-cached-base
path below remains supported and avoids duplicating frozen weights per checkpoint.

[SINGLE_COMPACT.md](SINGLE_COMPACT.md) documents the single-file compact
safetensors container with embedded metadata, default FP32 storage and the same
external frozen-base dependency. Existing directory packages remain supported.

The model includes **both trained VLM and bridge**: 721 VLM tensors plus 46
bridge tensors, totaling 4,470,027,048 parameters. The bridge includes the
shared projection, forty FP32 gate offsets, and rank-8 per-segment scale, shift,
down and up tensors. Original prefix10500 supplied the initial VLM; the trained
VLM must replace its active weights at evaluation. The bridge warm start is
exactly v2-final checkpoint405, manifest
`d85d13a059106de1d342d708230cfd9983a2ffaec868240bc291e5ca7a8b3a63`.
Neither old full-VLM675/700/705 nor an adapter500 bridge is substituted.

## Three distinct artifacts

| Artifact | Approximate decimal size | Meaning |
| --- | ---: | --- |
| Local `port_v3_split_resume_v1` | 53.65 GB | FP32 model masters, Adam, runtime and rank RNG; training continuation |
| Published `port_v3_inference_shards_v1` | 17.89 GB | Exact FP32 model masters and metadata; **not optimizer-resumable** |
| New `lingbot_prism_segment_inference_v1`, `--precision forward` | 8.94 GB | Actual inference VLM and bridge values; **not resumable or standalone** |

The compact tensor payload is **8,940,054,176 bytes**. The measured single
`model.safetensors` file is **8,940,173,232 bytes**. All weights except the forty
FP32 gates are BF16, exactly as the training forward copies. The optional
`--precision masters` keeps all FP32 values (17,880,108,192 tensor bytes); the
loader still casts to the same BF16/FP32 forward dtypes. Tests check both modes.
Only the forward mode has been materialized from formal checkpoint5.

Both modes need the existing full frozen base once, with manifest SHA256
`e7341433e5803024862260a52f072d3ab6af6b0e142bb712ac1bbc9f118b2ea3`.
This approximately 59.7 GB package contains Star/Wan/action expert, T5, CLIP,
VAEs, original prefix architecture and inactive parameters, tokenizers,
normalization, and pinned implementation assets. Its old bridge and active VLM
weights are superseded. No frozen weights are copied into each v3 checkpoint.
No downloads or original machine-path lookups are permitted by the loader.

V3's frozen digest differs from v2 because its trainable set differs. The loader
reconstructs the exact v3 exclusion/deduplication order and verifies the actual
remaining model parameters against the training digest
`6bff6f3960df918c33b2b3980bca9a5c8b5d15436d49bc7a70c807d06958d68a`.
It also verifies original-prefix initialization, parent405, calibration,
source hashes, tensor keys, shapes, dtypes and finiteness.

## CPU export

Use the small shared `run_base` and a complete model-shard transport package
created by the training tools. They may be downloaded from the training run's
existing backup, or staged locally from a stable committed checkpoint:

```bash
# SHARED_BASE is the verified run_base for this exact run.
# This stage command copies model shards and metadata, never Adam/RNG payloads.
CUDA_VISIBLE_DEVICES='' python PrismWAMPort/s1_v3_transport.py stage \
  --run "$RUN" --checkpoint "$RUN/checkpoint_00000005" --out "$MODEL_SHARDS"

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python PrismWAMPort/evaluation/segment_checkpoint.py \
  --shared-base "$SHARED_BASE" --package "$MODEL_SHARDS" \
  --frozen-base "$FROZEN_BASE" \
  --expected-run-id 27d32e535ff94e5a961cc5d0bfed3520 --expected-step 5 \
  --precision forward --out "$OUTPUT/segment_step5" \
  --identity-out "$OUTPUT/step5_identity.json"
```

Do not use an acceptance/sanity checkpoint in place of the formal run. Pin a
verified model-only copy before rolling retention can remove a checkpoint, or
use a permanent milestone. Failed or partial directories are not overwritten.
The exporter verifies the published transport contract and uses
`torch.load(weights_only=True, mmap=True)` only for verified model shards.
Runtime metadata is also loaded with `weights_only=True`; rank RNG is never
unpickled. The source resume checkpoint stays untouched.

Conversion holds one output tensor and one source shard at a time, writes one
safetensors file sequentially, and then compares every byte against an
independent reconstruction from the FP32 masters. It checks free space before
materialization. Adam and rank RNG are omitted. Original non-tensor index and
provenance records are retained for integrity; historical audit paths are not
opened. Completion is sealed only after the tensor conversion/reload pass.
The real formal step5 export, including strict base verification, took 161.77
seconds and peaked at 2,148,820 KiB RSS (2.05 GiB) on the B300 host with CUDA
disabled and two CPU threads. This is a CPU storage measurement, not GPU latency.

## CPU construction and GPU policy entry points

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python PrismWAMPort/evaluation/full_policy.py \
  "$OUTPUT/segment_step5" --frozen-base "$FROZEN_BASE" \
  --expected-run-id 27d32e535ff94e5a961cc5d0bfed3520 --expected-step 5 \
  --report "$OUTPUT/step5_cpu_reload.json"
```

Full CPU model construction needs approximately 70–100 GB host RAM. Use the
existing compatible Python3.10 / PyTorch2.9.1+cu130 / Transformers4.57.3 runtime
and matching attention dependencies; do not update a shared environment. CPU
construction temporarily exempts only the GPU availability check during meta
construction and does not validate GPU attention kernels or action inference.
Formal step5 passed the exact source-cast/reload check for all 767 tensors and
full CPU architecture construction, including the actual frozen-parameter
digest. The CPU suite passed 59 tests. No v3 GPU forward or simulator rollout
has been verified. The pinned tokenizer emits a Transformers regex warning;
preprocessing remains unchanged from the training assets.

After coordinating a GPU and holding its cooperative lock, the same service and
RoboTwin entry points from [`CONVEX_CHECKPOINT.md`](CONVEX_CHECKPOINT.md) accept
this schema. Replace the checkpoint, run ID and step arguments:

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" python PrismWAMPort/evaluation/serve_full_policy.py \
  --checkpoint "$OUTPUT/segment_step5" --frozen-base "$FROZEN_BASE" \
  --expected-run-id 27d32e535ff94e5a961cc5d0bfed3520 --expected-step 5 \
  --depth-mode gt --out "$OUTPUT/policy_smoke" --max-chunks 1
```

The service requires at least 72 GiB free VRAM. One coordinated B300 is the
planned validation resource; actual v3 peak VRAM, latency and finite actions
must be measured. A simulator smoke additionally requires the pinned RoboTwin
source/assets/environment described in the linked entry-point documentation.
No expert collection/precheck, hidden scene filtering, policy retry or full
campaign is performed. GT depth is explicit; online calibrated predicted depth
remains blocked on camera-pose integration. Offline cached teacher-depth
fixtures are labeled separately. Expert attempts, policy episodes, policy errors
and infrastructure errors remain separate counters.

## Saved semantics and sensitivity

Gain is loaded from the checkpoint boundary, never forced by the evaluator.
This run stores gain 0.9 from initialization onward, offset cap 0.1, residual
rank 8, and the saved anchor schedule position. Each layer uses
`clamp(saved_gain + offset_cap*tanh(learned_gate), 0, 1)`.

The exporter derives segment sizes from the pinned prefix's live meta
architecture using its original query-span helper. For this model they are
72 language, 8 current-depth and 8 future-depth positions; the remaining prefix
positions form the patch segment. Runtime checks the live layout before using
the corresponding residual rows. A changed tokenizer width or segment order
is rejected. The four residuals operate after the shared projection and before
frozen `img_emb`; both image contexts use shared frozen K/V and masked RMS
matching. No legacy KV LoRA is installed.

`run_action_sensitivity.py` and the eight-shard coordinator accept the generated
`--identity-json`. Use the code-manifest command and coordinated launch in
[`CONVEX_CHECKPOINT.md`](CONVEX_CHECKPOINT.md). The 20 fixed observations, two
seeds, 40 bitwise identity cases and 440 paired condition forwards are unchanged.
V3 additionally asserts that residual bounds match the live sensitivity spans.
All trained residuals remain installed in every condition. Mask ablations act
after residual/`img_emb` and also change masked RMS matching. VLM-off zeros both
scheduled gain and all learned offsets, restoring both afterwards. T5, future
depth and direct depth-CLIP edits retain their explicitly documented scope.

Global sensitivity is mean paired RMS divided by mean measured fixture jitter;
the count column uses the selected, disclosed threshold. These measurements are
not task success or proof of beneficial dependence. Existing clean teacher-depth
fixtures are not the missing teammate fixtures and do not establish a direct
replication of that table.
