# LingBot10500 → PrismWAM-Star depth adapter (S0 research port)

Adds frozen LingBot prefix context to the depth expert of released Star through learned `P:2560→1280`, the existing `img_emb`, and independent cross-attention. Each of forty shared blocks computes `o(text + CLIP + .5*tanh(theta)*VLM)` with one output projection. Rank32 k/v LoRA applies only to the VLM invocation. RGB retains the original two-part context; action reads depth, not VLM directly. Shared RGB/depth block identity is preserved. The 29,492,520 adapter parameters are the only trainable parameters.

**Status: frozen-prefix/S0 and bounded four-GPU S1 engineering pass; full raw-depth preprocessing and final cache/model verification passed. Table-plane calibration remains unverified. Not for contest submission.** The historical S0 test used five diagnostic updates on one replicated window. The subsequent S1 engineering pilot below uses distinct windows and interrupted-resume replay. No full S1/S2 training or broad evaluation was started. No claim is made that the reconstructed flow loss is Star's unpublished training objective, or that user authorization establishes contest eligibility. Geometric occluders and table translation remain disabled.

## S1 engineering acceptance (2026-10-22)

The causal loader, valid-element depth/action losses, FP32 master/gradient accumulation, selective depth-only dropouts, original V6 photometric recipe with geometry disabled, fixed Star statistics, stochastic schedule, episode holdout and atomic complete resume are implemented. See [S1 contracts and usage](S1.md), [configuration](s1_config.json), and [acceptance receipts](evidence/s1_engineering_20261022/summary.json).

Thirty-four CPU logic/adapter/monitor/batching/patch tests and three archive safety tests pass. A bounded four-B300 pilot used64 distinct windows in its first global64 update and passed loaded temporal-VAE causality, exact zero-gate stochastic noise parity, exact interrupted resume, selective-dropout backward and frozen-weight hashes. Two effective diagnostic update states were evaluated; the second was repeated after restoring. Deterministic training updates measured61.432–61.576s, peak71.75GiB allocated/72.30GiB reserved per GPU. Training-backend determinism is an explicit reproducibility choice; original inference entrypoints are unchanged. A prior nondeterministic run reproduced inputs/losses/LR but not exact optimizer bits; its failure is disclosed.

All50 pinned legacy clean archives are downloaded and verified:2500episodes,552287frames. The user-authorized1200-token/batch16 full raw-depth pass completed in49m29.9s on eight B300 GPUs, reusing32 verified pilot episodes. All2500episodes/1656861views passed full source/output hashing, finite-positive checks and coverage verification; the2250/250 manifest and zero-update model compatibility check passed. No long S1/S2 run has started. Calibration is **not accepted**: projected camera/table geometry is consistent, but visible-table selection and teacher metric depth need further validation. Neither unavailable generator metadata nor batch bit-exactness is an external prerequisite. Per-frame/episode affine-fit thresholds are provisional scientific checks, not immutable rules. The explicitly approved raw recipe is accepted by hash without claiming calibration. Do not silently apply target corrections or interpret the engineering pass as calibrated data-quality acceptance.

Warmed one-B300 batch1 throughput for both teachers:256tokens61.78views/s;1200tokens24.78views/s;3600tokens16.28views/s, including transfers. These are bounded repeated-view measurements, not streaming corpus timing. Default3600 tokens imply~7.2h under ideal four-worker scaling before calibration/shared-I/O overhead. Larger256-token batches are faster; source mixed-precision batch-shape differences shrink to2.93mm p99 after Star clipping/FP16 storage, with0.040% of pixels above1cm. That target-domain evidence is more relevant than a blanket raw-depth3mm threshold, but does not by itself validate target quality. Details and separate loading/model/I/O/memory measurements are in the receipts.

The localized vision patch projection fix preserves B1/B4 prefix hidden states and all36 KV layers bit-for-bit while removing the cuDNN slow Conv3D fallback. Prefix time is0.187s/B1 and0.196s/B4; complete single-GPU16-sample steps including decoding improve from60.53→19.38s/B1 and53.19→12.12s/B4. The latter timings exclude distributed synchronization. See [fix evidence](evidence/prefix_patch_20261022/summary.json) and the final section of [S1 contracts](S1.md). Production remains four GPUs/global64; no long training has started.

## Sources and runtime

- [PrismWAM](https://github.com/THUSI-Lab/PrismWAM), pinned `db87a67bc0e23c2572224078fdb67daab4a58f3d`; Star core last changed `d6670b01d782aef29592daf75a727cd7e3d08917`.
- [Star weights](https://huggingface.co/THUSI-Lab/PrismWAM-Star), pinned `4bee934a2e0c3b0244afadf0821e990e738d4c78`; assets and Wan encoder revisions in `assets.json`.
- Matching step10500 package: this repository's `formal-10500-utils` at `03b7cb787ce6e01731e907bede236488d2ab1134`. Official base: [Robbyant LingBot-VLA-v2](https://github.com/Robbyant/lingbot-vla-v2).
- Design reference: [user-generated proposal](https://claude.ai/artifact/2dUU5QavtccrDZor3x7Svk). Its policy claims are unverified, and it is not contest authority.

Tested runtime: Python3.10.21, PyTorch2.9.1+cu130, Transformers4.57.3, BF16 model/adapter weights, FP32 scalar gates/timesteps and source FP32 norm arithmetic. Star uses its original PyTorch SDPA; LingBot uses original vision FlashAttention2 and VLM `flex_cached`. Official `flash-attn==2.8.3.post2` was built with CUDA13.1 for architecture100 in a SIM-only overlay, using Ninja/MAX_JOBS8/NVCC_THREADS2. Wheel SHA256 is recorded in `evidence/runtime_acceptance.json`. The initial serial four-architecture build and logs were preserved before replacing only that verified task-owned process tree. The existing shared interpreter/environment was not modified. The frozen LingBot policy constructor selects float32 matmul precision `high`; no top-level model compile was requested.

The Star policy file actually loaded had SHA256 `bd9c95e04d760f06db040a4bc58b3752defdabd754ccc59e73fe3e25463d69bf`. All `mot` and `proprio_encoder` tensors loaded strictly, with **zero missing/unexpected keys**, representing **18,665,093,774 unique frozen parameters**. No frozen timed module used random weights. Only adapter initialization and test inputs were random. Per-rank load receipts are in `evidence/s0_extended_rank*.json`.

## Actual prefix and integrated four-GPU S0

`s0_prefix.py` uses frozen `FeatureTransform`, original deployment Float32 Resize(256,256), the bundled processor/tokenizer, BF16 model inputs and parameters, original query tokens/shared projections, and reconstructed non-persistent rotary buffers. All1713 source/checkpoint state keys and shapes match;726 retained tensors load with runtime-hash checks and987 excluded state tensors remain meta. The original policy constructor removes the two unused LM heads. The excluded-state assertion includes persistent MoE buffers, not just parameters. The reference `sample_actions` is intercepted immediately after prefix fill; no unloaded suffix executes.

B1 and B2 hidden states and all36 layers of KV cache are **elementwise exact** against that reference at matching BF16 precision/backend. Actual prefix shape is `[B,286,2560]`, with233 unmasked tokens for the selected instruction. All five input-perturbation tensors are retained and evaluation remains identity. Prefix has zero trainable parameters. The fixed-grid visual cache is invalidated on grid/batch changes without changing the upstream position computation. Standalone B1 prefix timing after two warmups:2.59666,2.60103,2.60966s; peak allocation9,311,073,792bytes/reservation9,661,579,264bytes. See `evidence/s0_prefix_v4/receipt.json`.

`s0_integrated.py` ran on four idle B300s on jumbotron2 under occupancy checks and cooperative locks. World4, microbatch1, accumulation1, effective batch4, the same official clean click_bell window replicated for a bounded diagnostic. All ranks passed actual-prefix zero-gate equality for both noise outputs at all ten denoising steps and the final action. Decoded depth `[1,1,9,384,320]` is finite. Actual CLIP and current-depth batching at B2 matches separate single-example calls and preserves distinct examples. RGB-VAE B2 training was not tested. All40 closed-gate gradients are nonzero under combined loss; projection and LoRA B gradients become nonzero after opening. Frozen parameters have no gradients.

Five diagnostic optimizer steps: two warmups, three measured, synchronized CUDA boundaries. Each step recomputes VLM, RGB VAE, CLIP, T5, current/future depth VAE and RGB prefill. No latent or text-feature cache substitutes for those encoders.

|Rank|Encoders + RGB prefill s|Forward + loss s|Backward s|Allreduce + optimizer s|Total s|
|---|---:|---:|---:|---:|---:|
|0|2.88533|0.12582|0.19721|0.01998|3.22834|
|1|2.87113|0.12496|0.19615|0.03552|3.22776|
|2|2.70945|0.12428|0.19662|0.19695|3.22730|
|3|2.69814|0.12414|0.19722|0.20779|3.22729|

Allreduce timing includes waiting for slower ranks. Individual measured totals3.21310–3.24059s. Peak per-rank allocation76,637,634,560bytes (71.37GiB), reservation77,359,742,976bytes (72.05GiB). These figures supersede core-only timings for this measured model pipeline, but do not measure a full training data loader or simulator. Excluded: model loading, disk I/O, JPEG decoding, mosaic/FeatureTransform, online depth estimation and simulation. The cached RGB-only teacher preparation took19.92578s for27views and is reported separately. Table-plane calibration remains pending; no calibrated training-data acceptance is claimed. The three measured steps on one repeated window do not support a full S1 duration forecast. All four processes and locks were released; receipts are under `evidence/s0_integrated_v1/`.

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
|Actual LingBot prefix/sample_actions parity|B1/B2 hidden and36-layer KV exact; actual286tokens|
|Estimated-depth future decode with actual encoders|Finite nine-frame output/actions; calibrated visual acceptance pending|
|Real encoder batching|CLIP/current-depth B2 exact; RGB-VAE B2 training not tested|
|Integrated four-GPU model timing|3.213–3.241s measured; I/O/online teachers/simulation excluded|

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

For the accepted prefix/integration path, install the exact FlashAttention overlay, provide the verified prefix export and the bounded clean/depth artifacts from `s0_data.py`, and use fresh output names:

```sh
export SIM_PREFIX_EXPORT=/your/verified/prefix10500
export SIM_PREFIX_GPU_UUID=GPU-uuid1
export SIM_PREFIX_RUN_ID=s0_prefix_new
export PYTHONPATH="$SIM_ROOT/runtime-extra:$SIM_ROOT/PrismWAM/src"
python s0_prefix.py
export SIM_PREFIX_ACCEPTED_RUN=s0_prefix_new
export SIM_INTEGRATED_RUN_ID=s0_integrated_new
python launch_s0.py s0_integrated.py
```

Integration refuses to run unless the named prefix receipt reports `FROZEN_PREFIX_B1_B2_EXACT_PASS`. The scripts require the previously verified `results/s0_data_v2/diagnostic.pt` clean estimated-depth window. Only five S0 updates run; the resulting adapter is a diagnostic artifact.

The launcher checks current process/memory/utilization state and holds all four locks through completion. It never stops other jobs. Run directories/logs must be preserved; do not replace a previous adapter checkpoint when repeating a core test—choose a fresh `SIM_ROOT` output workspace while reusing model assets through local links.

## Prefix provenance and remaining depth calibration

`extract_prefix.py` streams one tensor at a time from verified DCP metadata, records every retained/excluded key, shape and source/runtime hash, verifies safetensors round-trip, and preserves all five input perturbation tensors. Current extraction retains726/excludes987 (action expert/projections and auxiliary prediction heads). The8,933,445,294-byte runtime export is BF16; all726 tensors differ from their sourceFP32 representation. Original DCP stays unchanged. This is an explicit runtime precision conversion, not losslessFP32 extraction.

`prefix.py` now passed the complete comparison described above. Initial failed loader attempts are preserved: the first constructed the inner flow without the policy's LM-head removal; the next exclusion check compared only parameters, omitting persistent MoE state buffers. Both checks were corrected to match the frozen constructor/state dictionary. No missing retained weights were ignored and no random replacement weights were used.

The original SSH transfer sustained60–125kB/s and was explicitly replaced by a user-authorized private Google Drive transfer. Only the verified task-owned rsync was stopped, and its partial destination remains unchanged. The new archive/folder were checked owner-only; sharing was not changed. Upload completed at about30MiB/s; B300 download took approximately85s (inferred from30-second logs). Archive SHA256 `c49634ad25d44e6bfb206f13097a395cce61cb034509e02124fabd53e63608f8` matched source/download; MD5 `a5655781327382ec78b24f3275d33720` matched source/Drive/download. Extraction into a fresh directory passed all726 tensor hashes. Private Drive IDs/links and large assets are kept outside Git. See `evidence/prefix_transfer.json`.

`estimated_depth.py` accepts only unaugmentedRGB and true normalized intrinsics, then calls MoGe2→LingBot-Depth; no GTdepth input exists. `s0_data.py` now tested27views (three cameras × frames16..48/stride4), wrote a bounded estimated-depth HDF5, and ran actual RGBVAE/CLIP/T5/depthVAE and ten-step released-Star inference. It decoded finite `[1,1,9,384,320]` depth and finite32×14actions. This is baseline Star, not VLM-integrated inference. One cold observation call took5.2763s, peak52,781,992,448bytes allocated/54,274,293,760reserved. Teacher estimation is timed separately in its receipt. The original source HDF5 has no depth datasets.

Visual inspection found coherent head-camera table/bell/arm structure, but40.77% of the estimated right-camera pixels exceeded the1.5m normalization range (head2.35%,left0%). Table-plane calibration and calibrated visual acceptance remain pending. The source MDM checkpoint has38unused `normal_head.*` tensors; the frozen depth-only implementation loads479tensors. Missingkeys=0, shapes match, and every loaded tensor was checked elementwise against the checkpoint. No unknown tensor is silently excluded.

The archive's episode0 seed is0; scene_info records no clutter, null wall/table textures, bell base0 and left arm. It does not record a table plane or simulator generation commit. Official LingBot's pinned evaluation simulator `13c3c47ff4312dd62484bcd51be034af55c062d1` uses a0.74m table, no clean height randomization, and D435320×240/fovy37° matching the archive's intrinsic matrix. That consistency does not establish the archive's generation revision, so the candidate plane was not applied. The source URLs/hashes and limitation are recorded in `evidence/table_plane_provenance.json`. No simulator depth labels or guessed scale/offset were used.

Prescribed sample: `TianxingChen/RoboTwin2.0`, revision`3dc3b798668feb99ac61cc9086d84cbcc3d79186`, `dataset/click_bell/aloha-agilex_clean_50.zip`, verified SHA256`4b959d712791792a6dba9a97fa31d81cb4393acd39874470ee19070f8dbeb212` (139,515,715bytes). Only episode0 and its instruction were used. EpisodeSHA256`b684ede1ef311df6adcd6f6c82fe9d4615c471a0ae8ad11a8c3aaca8e2d82a9d`. Its81frames contain per-camera `intrinsic_cv`, `extrinsic_cv`, `cam2world_gl`; left-wrist extrinsics vary and are used time-aligned. Source frames are240×320RGB, with no speculative resize/calibration substitution. All243required-camera frames are unmarked legacy JPEGs; decoding uses the official shared XPolicyLab helper at`fa431ecd893ee706883e64fe5fe1464ec8cd928d` without an additional channel swap. Decoder revision is distinct from dataset/simulator revision. See sample, decoder and depth receipts under `evidence/`.

The bounded data script requires local `MOGE_WEIGHTS`, `LINGBOT_DEPTH_WEIGHTS`, `SIM_DATA_GPU_UUID`, `SIM_ROOT`, `SIM_LOCK_ROOT` and optionally a fresh `SIM_DATA_RUN_ID`. It reuses estimator weights without changing them and refuses an existing result directory. All original/failed outputs are preserved outside Git.

The upstream MIT notice is retained in `LICENSE`; imported Wan components retain upstream Apache-2.0 notices in the pinned checkout. Weights/data retain their own licenses and are excluded from Git.

B8 batching and one-batch-ahead CPU prefetch now pass exact production checkpoint/replay. The default launcher remains global64; an explicit B8/global1024 preset is provided without launching training. See [measurements and caveats](evidence/microbatch_20261022/README.md) and [frozen-model compute audit](evidence/microbatch_20261022/COMPUTE_AUDIT.md).
