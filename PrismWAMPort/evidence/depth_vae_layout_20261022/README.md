# Depth VAE channels-last backend gate: not adopted

The isolated test used the released frozen depth VAE, PyTorch2.9.1+cu130/cuDNN9.13, BF16, deterministic settings, original causal chunking/padding, and two real clean windows (initial and terminal) from the paired manifest. Both styled current-depth conditions and unchanged nine-frame target windows were encoded. Each case had two warmups and three timed encodes; profiler disabled. No gradients were required and no production source/model was changed.

The experiment changed only Conv3d input and weight layout immediately after the existing causal padding. Selected backend signatures changed from37 SlowDilated3d/6 cuDNN to2 SlowDilated3d/41 cuDNN. These counts are distinct module/input-shape signatures, not elapsed-time shares or total calls.

| Case | Reference | Channels-last | Relative latent RMS difference | Maximum absolute difference |
|---|---:|---:|---:|---:|
| Initial styled condition |22.425ms|4.428ms|0.8477%|0.0390625|
| Initial target |108.735ms|25.601ms|0.6562%|0.04296875|
| Terminal styled condition |22.422ms|4.411ms|0.7588%|0.0390625|
| Terminal target |108.254ms|25.611ms|0.6911%|0.078125|

All latents were finite and shapes unchanged, but none matched exactly. **The initial exactness gate did not accept this candidate for production.** A later optional downstream assessment is recorded in `../vae_optional_quality_20261022/README.md`; non-bitexact output alone is not treated as proof of unacceptable training quality. Different BF16 convolution accumulation can explain this behavior; the test does not establish whether downstream learning would tolerate the change. No downstream loss/gradient acceptance or whole-pipeline timing was run after this failure, and the4–5x encoder speedup is not a claimed training speedup.

This confirms a recurring backend/launch bottleneck rather than just first-optimizer startup. The safe adopted performance change remains guarded Wan patch projection at9f835c5, measured6.22% higher whole-pipeline throughput. A possible future exact alternative would batch the reference convolution's bias/GEMM operations while retaining its accumulation behavior; general overlapping VAE convolutions need a separate bounded correctness/memory gate and cannot reuse the nonoverlapping patch transform blindly.

PID2250483 completed; its GPU0 lock was released. No full S1 launch. `receipt.json` contains source hash, actual backend signatures, timings and latent differences; `release.json` records release. The standalone script is `PrismWAMPort/benchmark_s1_depth_vae_layout.py` and requires explicit root, manifest, output, GPU and shared lock-root arguments. Only use a new output directory and idle locked GPU.
