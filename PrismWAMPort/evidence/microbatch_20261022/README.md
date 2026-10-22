# Fixed-prefix microbatch and CPU prefetch validation

The fixed prefix is commit `f372f4f9a19395f22127f1d8c0d2766242b56044`. These runs use the existing raw-depth recipe and clean source hashes. No long S1/S2 run, REAL/Sharpa work, model redesign, or latent-cache generation was launched.

## B4 versus B8

One B300, the same 16 distinct real task/windows (including terminal windows), actual HDF5/JPEG loading and augmentation, forward, backward and optimizer. One warmup and two measured repetitions per batch; adapter/optimizer reset per repetition. OS page cache was warm, and lazy optimizer allocation remains included. The four-GPU check below reuses the optimizer across updates.

| Microbatch | Mean seconds / 16 examples | Examples/s | Peak allocated GiB | Peak reserved GiB | Peak process GiB |
|---|---:|---:|---:|---:|---:|
| 4 | 12.0485 | 1.3280 | 114.7175 | 116.9414 | 117.7422 |
| 8 | 10.6633 | 1.5005 | 172.3904 | 181.1719 | 181.9727 |

B8 improves throughput by 12.99%. Timesteps, targets and masks exactly match separate-example references. B8 loss differs from the mean single-example reference by 0.0814%, within the existing 1% BF16 smoke-test bound. Across complete updates over the same 16 examples, B4/B8 loss differs relatively by 4.19e-8 and gradient norm by 0.0182%. No frozen gradients appear. This is numerical engineering evidence, not convergence or policy-quality validation.

The 80% device-memory guard skipped B16 without an OOM. Linear interpolation from B4/B8 allocation puts B12 near 230 GiB, above the roughly 215 GiB budget. B12 was not executed. B8 is the best tested batch, not a claim of an exhaustive optimum.

## Four-GPU global1024 diagnostic

B8 uses four ranks and accumulation32. One warmup followed by two measured updates took 168.9803 and 169.8619 seconds (mean169.4211s, approximately6.044 examples/s). Peak memory per GPU:172.6199GiB allocated,181.2754GiB reserved,183.1094GiB sampled process memory.

All ranks passed finite-gradient and frozen-parameter checks. Each update had1024 distinct windows and exact global ordinals. All processes exited, returncode0, all four locks released. The earlier B4/accumulation64 run averaged191.1434s. Both use the same disjoint per-rank episode subsets, but B8 uses the production rank-strided sample-consumption helper, so window ordering differs from the historical B4 diagnostic. The controlled 16-window single-GPU comparison above isolates grouping more directly.

## Utilization and paired CPU prefetch

A120-second,500ms sample during the B8 diagnostic found0% GPU utilization in17.0–18.3% of samples on active GPUs0–3. Most consecutive zero samples spanned approximately0.5–1s; one run spanned3.5–4.5s near an update boundary. NVML sampling is coarse and these are sampled durations, not kernel-level timelines. GPUs4–7 were intentionally idle. Workers averaged1.25–1.27 CPU cores; three recorded0 physical read bytes during the sample while reading242–253MiB through file APIs, consistent with warm page cache. These facts do not establish a storage-bandwidth bottleneck.

The warmed stage receipts show26.98s loading/augmentation per169.42s update. The added one-worker CPU prefetch prepares at most one microbatch ahead; CUDA encoding, text caching and optimizer work remain on the caller. It consumes no samples beyond the current optimizer update and drains before checkpointing.

A paired one-GPU B8 test used32 distinct windows, three optimizer updates per mode, one warmup/two measured. Serial21.0237s versus prefetch18.8686s:11.42% greater throughput. Exposed loading wait fell from3.0715s to0.5834s; peak process memory stayed about182.05GiB. Sample identities/order, augmentation/noise/timestep/mask traces, losses, LR/gradient norms, and final FP32 master/Adam state were exact. Frozen weights remained unchanged. See `prefetch/receipt.json`.

## Production integration and acceptance

`S1Config.microbatch` and `cpu_prefetch` are checkpoint-provenance fields. The production helper preserves per-example ordinal-derived RNG, masked per-example loss weighting, the202-tensor/29,492,520-parameter adapter allowlist and frozen model boundaries. The default launcher preset remains global64, now4×B8×accumulation2. The explicit `s1_config_global1024_b8.json` preset is4×B8×accumulation32. Both retain existing LR values and schedule; choosing global1024 does not automatically rescale the update/sample budget.

The actual production trainer passed a bounded four-GPU B8/prefetch/global1024 pilot on3152 source windows from16 clean training episodes, with16 held-out episodes. Warmup149.3300s, uninterrupted second update143.4478s, and checkpoint-restored replay144.1428s (maximum rank time). All ranks reproduced sample/noise/dropout traces, loss, LR and complete FP32-master/Adam/scheduler state exactly. Each update covered1024 distinct windows. Frozen encodings were detached; rank0 frozen-weight hashes match before/after; VAE causality, zero-gate parity and forced selective-dropout backward passed. See `acceptance/summary.json` and per-rank receipts. This pilot uses initial training gates/dropout ramp and a bounded subset, whereas the prior throughput diagnostic used gates0.01/full-ramp conditions; the controlled one-GPU prefetch comparison is the direct before/after speed evidence.

Thirty-seven CPU tests pass, including grouping invariance across epoch boundaries, one-batch-ahead prefetch equivalence and consumed-cursor resume checks. Existing checkpoints with different source/config provenance are intentionally rejected rather than silently converted.

## Launch decisions remain separate

The explicit global1024 preset covers485.6875 updates per497344-window pass; update486 crosses the epoch boundary. A100-update checkpoint interval covers102400 examples,20.59% of one pass. At3000 updates the sample budget is3072000 examples,6.1768 passes, versus192000 examples/0.3861 passes at global64. The LR horizon3000, warmup200 and dropout ramp300 are unchanged in update units. A long run still needs an explicit launch decision and a deliberate sample-budget/schedule choice. Timing estimates exclude validation/checkpoint-writing overhead and are not a policy-quality acceptance.
