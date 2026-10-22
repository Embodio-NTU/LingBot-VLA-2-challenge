# LingBot10500 → PrismWAM-Star depth adapter (S0 research port)

Adds frozen LingBot prefix context to the depth expert of released Star through learned `P:2560→1280`, the existing `img_emb`, and independent cross-attention. Each of forty shared blocks computes `o(text + CLIP + .5*tanh(theta)*VLM)` with one output projection. Rank32 k/v LoRA applies only to the VLM invocation. RGB retains the original two-part context; action reads depth, not VLM directly. Shared RGB/depth block identity is preserved. The 29,492,520 adapter parameters are the only trainable parameters.

**Status: core S0 passes; integrated S0 is incomplete. Not for contest submission.** No S1/S2 training or broad evaluation is authorized or implemented by the launcher. No claim is made that the reconstructed flow loss is Star's unpublished training objective, or that user authorization establishes contest eligibility. Geometric occluders and table translation remain disabled.

## Sources and runtime

- [PrismWAM](https://github.com/THUSI-Lab/PrismWAM), pinned `db87a67bc0e23c2572224078fdb67daab4a58f3d`; Star core last changed `d6670b01d782aef29592daf75a727cd7e3d08917`.
- [Star weights](https://huggingface.co/THUSI-Lab/PrismWAM-Star), pinned `4bee934a2e0c3b0244afadf0821e990e738d4c78`; assets and Wan encoder revisions in `assets.json`.
- Matching step10500 package: this repository's `formal-10500-utils` at `03b7cb787ce6e01731e907bede236488d2ab1134`. Official base: [Robbyant LingBot-VLA-v2](https://github.com/Robbyant/lingbot-vla-v2).
- Design reference: [user-generated proposal](https://claude.ai/artifact/2dUU5QavtccrDZor3x7Svk). Its policy claims are unverified, and it is not contest authority.

Tested Star runtime: Python3.10, PyTorch2.9.1+cu130, Transformers4.57.3, BF16 model/adapter weights, FP32 scalar gates/timesteps and source FP32 norm arithmetic, original PyTorch SDPA. This reused an existing environment read-only. Missing FlashAttention2 is being built in a SIM-only overlay from official `flash-attn==2.8.3.post2`; no alternate attention backend is accepted as original-prefix parity. Do not modify a shared training environment.

The Star policy file actually loaded had SHA256 `bd9c95e04d760f06db040a4bc58b3752defdabd754ccc59e73fe3e25463d69bf`. All `mot` and `proprio_encoder` tensors loaded strictly, with **zero missing/unexpected keys**, representing **18,665,093,774 unique frozen parameters**. No frozen timed module used random weights. Only adapter initialization and test inputs were random. Per-rank load receipts are in `evidence/s0_extended_rank*.json`.

## Measured full-shape synthetic core S0

Execution: four free B300s on `jumbotron2`; UUIDs in receipts. World4, microbatch1/rank, accumulation1, effectivebatch4; replicated core, checkpointed depth/action suffix, detached RGB KV cache, manually averaged adapter gradients. No FSDP. Two warmup steps and three measured steps, CUDA synchronization around forward/backward/allreduce+AdamW. One initial optimizer warmup cost approximately3s. No compile was requested.

| Rank | Mean forward s | Mean backward s | Mean allreduce+optimizer s | Mean total s |
|---|---:|---:|---:|---:|
|0|0.16553|0.24815|0.01230|0.42598|
|1|0.16592|0.24782|0.01197|0.42571|
|2|0.16604|0.24768|0.01226|0.42598|
|3|0.16485|0.24720|0.01316|0.42522|

Measured individual steady steps: 0.382–0.513s. Peak allocated46,035,028,992bytes (42.87GiB), reserved47,414,509,568bytes (44.16GiB) per rank. Short-run variability is visible in the raw receipts; this is not a robust end-to-end throughput forecast.

The full 384×320 grid uses RGB `[B,16,2,48,40]`/960tokens and depth `[B,16,3,48,40]`/1440tokens with a separate `[B,16,1,48,40]` depth condition. Action `[B,32,14]`, text+proprio `[B,129,4096]`, CLIP `[B,257,1280]`, synthetic prefix `[B,290,2560]`. CPUFP32 noise offsets0/1/2 are retained. **290 is a synthetic token count, not a verified LingBot observation.** B1 and B2 were tested. All three depth latent positions are denoised.

Included in timing: adapter projection, existing depth img_emb, full depth/action MoT, depth/action output heads, loss, backward, gradient averaging and AdamW. Excluded: actual VLM, CLIP/T5, RGB/depth VAEs, preprocessing, estimated-depth teachers, RGB prefill, dataset I/O, action denormalization and simulation. No full S1 duration is claimed. A core-only arithmetic budget at global64/accum16 would multiply microbatch compute, but encoder/I/O costs and actual accumulation have not been measured.

| Acceptance gate | Outcome |
|---|---|
|Original noise method vs differentiable core|Exact on all four ranks|
|Zero gates, inference and differentiable training|Exact on all four ranks|
|Ten denoising steps, B1|Depth and action elementwise exact each step|
|B2, padded context|Zero-gate core parity passes|
|Gate gradients|All40 finite/nonzero under combined loss|
|Projection/LoRA gradients|Zero at closed gates; P/B learn after opening; A learns after B update|
|Frozen weights|No gradients; rank0 full frozen SHA before/after identical|
|Adapter save/reload|Exact on all four ranks|
|Final gate topology|No action-only gradient; nonzero depth-loss gradient|
|Actual LingBot prefix/sample_actions parity|Pending weight transfer and exact runtime|
|Estimated-depth future decode with actual encoders|Finite nine-frame output/actions; calibrated visual acceptance pending|
|Real encoder batching|Pending; core B2 tested separately|
|End-to-end training speed|Unmeasured|

Recovered test failure: the first extended test called `float(None)` for the final gate's absent action-only gradient. The model was behaving correctly; the test now explicitly accepts an absent or zero gradient and requires nonzero depth gradient. Initial GPU launch rejected4MiB residual driver accounting; launcher now permits≤8MiB only with zero utilization, no compute process and all four cooperative locks held. Logs remain in the isolated run workspace.

## Reproduce bounded tests

Clone pinned PrismWAM into `$SIM_ROOT/PrismWAM`, place this directory's scripts in `$SIM_ROOT`, and download only manifest-listed assets to `$SIM_ROOT/weights/<repo>/`. Use a compatible isolated interpreter. Set machine paths and UUIDs locally:

```sh
export SIM_ROOT=/your/isolated/sim
export SIM_LOCK_ROOT=/your/shared/cooperative-gpu-locks
export SIM_GPU_UUIDS=GPU-uuid1,GPU-uuid2,GPU-uuid3,GPU-uuid4
export PYTHONPATH="$SIM_ROOT/PrismWAM/src"
python -m unittest test_adapter -v
python launch_s0.py s0_core.py
python launch_s0.py s0_extended.py
```

The launcher checks current process/memory/utilization state and holds all four locks through completion. It never stops other jobs. Run directories/logs must be preserved; do not replace a previous adapter checkpoint when repeating a core test—choose a fresh `SIM_ROOT` output workspace while reusing model assets through local links.

## Prefix and depth work remaining

`extract_prefix.py` streams one tensor at a time from verified DCP metadata, records every retained/excluded key, shape and source/runtime hash, verifies safetensors round-trip, and preserves all five input perturbation tensors. Current extraction retains726/excludes987 (action expert/projections and auxiliary prediction heads). The8,933,445,294-byte runtime export is BF16; all726 tensors differ from their sourceFP32 representation. Original DCP stays unchanged. This is an explicit runtime precision conversion, not losslessFP32 extraction.

`prefix.py` is an **untested integration scaffold** that checks complete source/DCP key and shape agreement, retains original prefix methods and exposes a comparison against the original `sample_actions` KV-fill. It aborts before any unloaded action suffix. Meta rotary buffers must be reconstructed from the exact configuration before acceptance. Do not report prefix parity before that comparison runs with matching preprocessing, weights, precision and attention backend.

At publication, the sole authorized SSH prefix upload was sustained at roughly60–125kB/s on payload files (not only setup), with no configured bandwidth limit. Preserve the existing process; never launch a competing copy. Once it has ended, a resume command is `rsync -az --partial --info=progress2 "$PREFIX_EXPORT/" b3002:"$SIM_ROOT/weights/prefix10500/"`. Verify manifest hashes after completion. No checkpoint upload to an external service or alternate host is permitted.

`estimated_depth.py` accepts only unaugmentedRGB and true normalized intrinsics, then calls MoGe2→LingBot-Depth; no GTdepth input exists. `s0_data.py` now tested27views (three cameras × frames16..48/stride4), wrote a bounded estimated-depth HDF5, and ran actual RGBVAE/CLIP/T5/depthVAE and ten-step released-Star inference. It decoded finite `[1,1,9,384,320]` depth and finite32×14actions. This is baseline Star, not VLM-integrated inference. One cold observation call took5.2763s, peak52,781,992,448bytes allocated/54,274,293,760reserved. Teacher estimation is timed separately in its receipt. The original source HDF5 has no depth datasets.

Visual inspection found coherent head-camera table/bell/arm structure, but40.77% of the estimated right-camera pixels exceeded the1.5m normalization range (head2.35%,left0%). Table-plane calibration and calibrated visual acceptance remain pending. The source MDM checkpoint has38unused `normal_head.*` tensors; the frozen depth-only implementation loads479tensors. Missingkeys=0, shapes match, and every loaded tensor was checked elementwise against the checkpoint. No unknown tensor is silently excluded.

Prescribed sample: `TianxingChen/RoboTwin2.0`, revision`3dc3b798668feb99ac61cc9086d84cbcc3d79186`, `dataset/click_bell/aloha-agilex_clean_50.zip`, verified SHA256`4b959d712791792a6dba9a97fa31d81cb4393acd39874470ee19070f8dbeb212` (139,515,715bytes). Only episode0 and its instruction were used. EpisodeSHA256`b684ede1ef311df6adcd6f6c82fe9d4615c471a0ae8ad11a8c3aaca8e2d82a9d`. Its81frames contain per-camera `intrinsic_cv`, `extrinsic_cv`, `cam2world_gl`; left-wrist extrinsics vary and are used time-aligned. Source frames are240×320RGB, with no speculative resize/calibration substitution. All243required-camera frames are unmarked legacy JPEGs; decoding uses the official shared XPolicyLab helper at`fa431ecd893ee706883e64fe5fe1464ec8cd928d` without an additional channel swap. Decoder revision is distinct from dataset/simulator revision. See sample, decoder and depth receipts under `evidence/`.

The bounded data script requires local `MOGE_WEIGHTS`, `LINGBOT_DEPTH_WEIGHTS`, `SIM_DATA_GPU_UUID`, `SIM_ROOT`, `SIM_LOCK_ROOT` and optionally a fresh `SIM_DATA_RUN_ID`. It reuses estimator weights without changing them and refuses an existing result directory. All original/failed outputs are preserved outside Git.

The upstream MIT notice is retained in `LICENSE`; imported Wan components retain upstream Apache-2.0 notices in the pinned checkout. Weights/data retain their own licenses and are excluded from Git.
