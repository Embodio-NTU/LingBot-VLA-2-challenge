# Why frozen Star/Wan still costs substantial compute

This port has a larger forward/activation workload than the original action VLA, but no matched historical LingBot timing receipt was found, so no original-versus-port wall-time multiplier is claimed.

The actual loaded Star model contains25,258,070,043 unique parameters; the frozen LingBot prefix contains4,466,667,063. The separately registered adapter projection adds3,278,080 parameters. Only202 tensors /29,492,520 parameters are trainable. The Star video expert reports16,421,093,224 parameters including its26,214,440 adapter parameters; its5120-wide,40-layer blocks are shared by RGB and depth, not duplicated. The action expert contains2,028,813,326 parameters; T5 has5,680,910,336; CLIP632,076,801; each VAE about126.9million. Child-module counts overlap and must not be summed. The loader's Wan2.2-TI2V-5B model identifier selects T5/tokenizer resources here; it does not describe the actual I2V expert's parameter count.

The original formal10500 checkpoint manifest contains6,375,917,806 tensor elements, of which4,466,667,063 are retained in this port's prefix. This is a checkpoint-shape count, not a complete original runtime inventory including external target teachers. Original configuration has `freeze_vision_encoder=false`, `train_expert_only=false`, `use_compile=true`, and training gradient checkpointing disabled. Original throughput is not available in the frozen run/config/provenance package inspected here.

## Gradient boundary

`S1Runtime` first freezes the Star model and prefix. The adapter installs trainable projection, per-layer gate and low-rank K/V branches. `checked_trainables` enforces the exact allowlist every update. Encoding runs under `torch.no_grad`: LingBot prefix, RGB/depth VAEs, CLIP, T5, state/text preparation, and RGB prefill produce detached tensors. Exact-prompt T5 contexts are already cached on CPU with a256MiB bound.

RGB prefill computes its40-layer K/V cache once per microbatch under `no_grad`. The depth/action forward reuses those K/V tensors and omits RGB query rows; it does not backpropagate through or recompute the RGB prefix during backward.

The depth and action suffix still participates in autograd. A trainable adapter in an early video block influences later frozen attention/MLP blocks, the mixed depth/action path and the output losses. Those frozen operations must compute input gradients to update the adapters. Freezing their weights eliminates weight gradients/optimizer state, not these input-gradient matrix multiplications or activation storage. The frozen image-context projection after the trainable adapter projection also must remain differentiable. Wrapping the suffix in `no_grad` would break the objective's adapter gradient path.

Only mixed attention checkpointing is enabled; video/action post-block checkpointing is false in the actual inventory. Mixed attention is recomputed during backward. No active nonzero Dropout modules were found. Training mode on the MoT is required by its checkpointing branch; it does not make frozen parameters trainable.

## Geometry and measured cost

Five RGB frames become two16-channel48×40 latent positions;2×24×20=960 RGB tokens after1×2×2 patchification. Nine depth frames become three latent positions;3×24×20=1440 depth tokens. There are32 action tokens. Suffix attention therefore has1472 query rows against2432 keys (cached RGB960 plus suffix1472), across40 layers and40 heads; video width5120, FFN width13824. RGB prefill separately computes960-token attention. These are logical attention shapes, not a FLOP measurement. Original LingBot uses its image/language/alignment prefix and50 action steps rather than this dense future-depth video suffix.

Before prefetch, the warmed B8/global1024 per-rank means were:

| Phase | Seconds/update | Approximate fraction |
|---|---:|---:|
| Loading and CPU augmentation |26.98|15.9%|
| Frozen encoders and RGB prefill |65.18|38.5%|
| Depth/action forward |26.99|15.9%|
| Backward and per-microstep gradient checks |47.29|27.9%|

Encoder65.18s includes prefix7.58, RGB VAE5.40, CLIP2.60, current-depth VAE5.89, target-depth VAE28.13, text/state0.07 and RGB prefill15.38 seconds. Do not add these subcomponents again to the encoder total. Allreduce/optimizer, barriers, memory polling and reporting account for the remainder. Diagnostic stage stamps synchronize CUDA; finite-gradient checks also cause synchronization. This profile supports CPU loading gaps and substantial frozen forward/backward compute, not an inference that utilization alone identifies disk I/O.

The original global1024 configuration was8GPUs×B16×accumulation8; ours is4GPUs×B8×accumulation32. Each current rank processes256 examples/update versus128 originally, and performs32 microsteps versus8. GPU count, batch shape, architecture, optimizer, kernels and checkpointing all differ. A fair throughput ratio requires a matched original run receipt or a separately authorized benchmark.

## Caching opportunities and limits

Prefetch is the tested straightforward improvement: same stochastic computation, overlapped CPU preparation, exact final training state,11.42% single-GPU throughput gain. No new feature cache was generated.

Static per-window caches of augmented RGB prefix/CLIP/RGB-VAE features or styled current-depth features would suppress their intended per-example randomization unless keyed by the complete augmented inputs and recipe. RGB prefill additionally depends on sampled noise, so caching only by window would change semantics. T5 caching is already implemented and its warmed measured cost is negligible.

Unaugmented target-depth VAE latents are a plausible exact cache: key the complete temporal window/padding, raw-depth/source hashes, preprocessing, frozen VAE weights and precision; retain masks. Per-frame latents cannot simply replace temporal-window encodings. A naive training-window FP16 latent cache would occupy about85.4GiB (497344×16×3×48×40×2 bytes), plus metadata, and would need exact real-window validation before adoption. This is a proposal only; no cache build was launched.
