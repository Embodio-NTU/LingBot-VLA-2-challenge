# Optional depth VAE layout: downstream quality and whole-pipeline assessment

Status: **promising opt-in candidate; production default unchanged**. A non-bitexact BF16 backend change is not automatically a quality failure. This bounded assessment follows the earlier layout gate and measures downstream effects rather than inferring them from exactness alone.

Baseline includes the adopted guarded Wan patch projection from9f835c5. One locked B300 GPU, same frozen weights/data cache, original causal padding/chunks and precision. The optional candidate converts actual Conv3d input/weight layout to channels_last_3d only when input/weight/bias do not require gradients; otherwise original convolution executes. No cache generation, model-weight change, long training, or production checkpoint was performed.

## Measured downstream behavior

Eight distinct held-out tasks/windows, three terminal windows, fixed per-example noise/timesteps, no augmentation/dropout in the quality comparison. Diagnostic adapter gates0.01 expose gradients. The same initial adapter/RNG state is restored before each comparison. Reported gradients are the full accumulated FP32 adapter gradient before clipping/Adam, not only gradient norms.

| Relative to reference B8 | Repeated B8 | Reference B4 | Optional VAE B8 |
|---|---:|---:|---:|
| Depth loss change |0|0|-0.0314%|
| Action loss change |0|0|+0.0143%|
| Gradient relative L2 difference |0|0.3119%|15.0878%|
| Gradient norm ratio |1|0.99955|0.96905|
| Approximate gradient cosine |1|0.999995|0.98875|
| Condition latent relative L2 |0|0|0.7069%|
| Target latent relative L2 |0|0|0.6321%|

Candidate condition/target latent norm ratios are0.999805/0.999884 and approximate cosines0.999975/0.999980. Thus latent scale is essentially retained and loss perturbations are small, while the gradient perturbation is substantially larger than the measured B4/B8 numerical variation. All values were finite; action targets, timesteps and masks matched exactly. Frozen parameter versions/absent gradients remained unchanged. This demonstrates neither convergence damage nor convergence equivalence.

The original CPU metric used FP32 reductions over long vectors, producing some raw dot-based cosine values slightly above1 even for exact repeats. `receipt.json` preserves those original numbers. `summary.json` reports approximate cosines using the norm identity `(1+q*q-e*e)/(2*q)` from recorded norm ratio q and relative L2 e. The published rerun harness uses FP64 CPU metric reductions; `benchmark_as_run.py` preserves the exact executed source/hash. No extra GPU run was made merely to recompute cosine statistics.

## Whole-pipeline benefit

Both modes include real HDF5/decode/augmentation, CPU prefetch, B8×4 accumulation, forward/backward and AdamW;32 distinct held-out windows per diagnostic update. Three updates per mode, first excluded; profiler disabled. Adapter/RNG reset between modes; diagnostic optimizer states are discarded and never become training checkpoints. Quality comparisons precede timing, so model kernels are warm; each timing mode still excludes its first optimizer update.

| Mode | Two measured updates | Mean | Peak allocated |
|---|---:|---:|---:|
| Reference |17.3161,16.9046s|17.1103s|172.8416GiB|
| Optional VAE layout |13.9857,13.9657s|13.9757s|172.8395GiB|

**22.43% higher throughput /18.32% less wall time**, additional to the adopted Wan patch baseline in this specific single-GPU test. This is not a measured global1024 throughput result. Both test modes keep the candidate's extra layout-weight copies resident (~0.24GiB), so the relative memory comparison is controlled but reference peak is slightly above the unmodified runtime's memory footprint.

## Recommendation

The speed benefit merits an opt-in short training/validation comparison when a run is authorized. Small held-out loss/scale changes do not justify rejecting it solely for non-bitexactness. Conversely, a15% gradient-vector change versus0.31% batching variation is too large to assert drop-in equivalence from this small sample. Keep the already validated default available and do not delay supervisor readiness. Choosing the faster numerical variant is a quality/run decision, not an automatic production toggle; no exhaustive convergence experiment is implied.

PID2254296 completed and released GPU0. `release.json` records release. No full S1 launch or other user's process changes occurred.
