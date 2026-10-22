# Frozen Wan patch projection: verified recurring-path improvement

The Wan RGB/depth patch convolutions are separate from the earlier LingBot prefix fix. Their released BF16 native Conv3d path launches per-channel copies. For the validated kernel/stride (1,2,2), zero padding and unit dilation, this change rearranges nonoverlapping patches and uses one batched add-bias matrix multiplication. Weights and biases retain their identity and values.

The optimization is enabled only while the convolution input, weight and bias do not require gradients. Any differentiable use retains the original convolution. This guard matters: the preliminary synthetic B8/two-frame input-gradient comparison differed by up to0.0625, even though all tested forward outputs were exact. That unguarded backward path was rejected, not adopted.

## Paired real-pipeline acceptance

One exclusively locked B300 GPU, B8, four accumulation microsteps,32 distinct real clean windows per update (including terminal windows), three updates per mode; first update excluded from timing. CPU prefetch enabled for both modes, real HDF5/decode/augmentation, warm OS cache, no feature cache. Adapter and RNG reset between modes; optimizer retained across the three updates within each mode. Profiler disabled. Diagnostic nvidia-smi polling was removed from both measured paths. This is a single-GPU comparison, not a new global1024 measurement.

| Measurement | Reference | Optimized |
|---|---:|---:|
| Warmed mean,32 samples |18.2200s|17.1534s|
| Peak allocated across measured updates |172.6181GiB|172.6120GiB|
| Peak reserved |181.2500GiB|181.2539GiB|

Throughput improved6.218%; wall time fell5.854%. The primary measured changes are RGB prefill and suffix forward, approximately0.53s less each per32-sample update. All sample/noise/timestep/mask/decision trace digests, losses, optimizer statistics (including gradient norm and LR), and final master/Adam/update state digests matched exactly. Frozen weights remained unchanged. Each of the two patch modules took12 optimized calls and12 reference calls, confirming no differentiable fallback occurred in the candidate mode. GPU process ended and lock was released.

The preliminary shape gate measured roughly130ms versus0.11–0.17ms for one B8 patch call. Those synthetic operator speedups must not be presented as whole-training speedups. Default `S1Runtime` now installs the guarded optimization; `optimize_wan_patch=False` disables it. Existing checkpoints retain the same tensors; strict source-provenance compatibility must be handled explicitly by the checkpoint owner rather than bypassed.

Five CPU tests passed: frozen forward, input-gradient fallback, trainable-weight fallback, disabled/odd-shape fallback, and rejection of overlapping convolution. Existing accepted full-pipeline four-rank checkpoint/replay predates this optimization; no new full training or multi-rank throughput claim is made here. Captured source hashes in paired_receipt.json identify the tested isolated runtime; the integration only adds the installation call already exercised by the benchmark.
