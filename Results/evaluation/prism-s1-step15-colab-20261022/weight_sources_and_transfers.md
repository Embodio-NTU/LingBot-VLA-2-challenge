# Frozen-weight sources and Colab transfer measurement

Most evaluated frozen checkpoint bytes are directly available from public Hugging Face repositories: 55,961,544,501 bytes (52.12 GiB), excluding tokenizers and simulator assets. This is a checkpoint download-size total, not VRAM or unique parameter storage. The exact hash-pinned inventory is in [public_weight_inventory.json](public_weight_inventory.json); all frozen files were verified before inference.

| Component | Public repository and pinned revision | Checkpoint download bytes |
| --- | --- | ---: |
| robotwin/action_stats.pt, robotwin/depth_vae.pt, robotwin/policy.pt, robotwin/rgb_vae.pth | [THUSI-Lab/PrismWAM-Star](https://huggingface.co/THUSI-Lab/PrismWAM-Star/tree/4bee934a2e0c3b0244afadf0821e990e738d4c78) | 38,091,934,420 |
| models_t5_umt5-xxl-enc-bf16.pth | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e) | 11,361,920,418 |
| models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth | [Wan-AI/Wan2.1-I2V-14B-480P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279) | 4,772,359,047 |
| model.pt | [Ruicheng/moge-2-vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal/tree/ca5f0e07ff01d3e5a364c1d954ed12ee1814b368) | 419,110,160 |
| depth/model.pt | [robbyant/lingbot-vla-v2-6b](https://huggingface.co/robbyant/lingbot-vla-v2-6b/tree/11c703bf6a5c1f45b3b69168482da11fdbba53d7) | 1,316,220,456 |

The original 37.33 GB Star policy is public in THUSI-Lab/PrismWAM-Star. Drive is our staging/cache location, not its only source. T5 and CLIP require the listed encoder checkpoints, not all diffusion-model files in those Wan repositories. The CLIP checkpoint contains more than the vision portion actually resident during inference.

Two indispensable artifacts are custom: the 726-tensor custom10500 LingBot prefix (8.935 GB archive) and the 118.03 MB step15 adapter. Public official LingBot weights cannot reconstruct the custom fine-tuned prefix or replace it without changing the evaluated model. Configuration, tokenizer assets, source patches and provenance must also match the preserved deployment. Layout/compatibility patches do not change frozen weight values. No additional base PrismWAM policy checkpoint is required by this verified Star deployment.

## Same-file test after all policy inference

The test used `robbyant/lingbot-vla-v2-6b`, revision `11c703bf6a5c1f45b3b69168482da11fdbba53d7`, `depth/model.pt`: 1,316,220,456 bytes, SHA256 `d70c5191eab853d436763b35d40ff99d13534b4bcd43e4d02823656968159e5b`. Both downloaded copies matched. No policy inference overlapped the test; it used no GPU computation or additional runtime.

| Method | Transfer including local fsync | MiB/s | Including subsequent SHA256 verification |
| --- | ---: | ---: | ---: |
| HF Hub 0.36.0 + hf_xet 1.7.0 | 8.656 s | 145.01 | 9.399 s / 133.55 MiB/s |
| Existing private DriveFS mount, four workers | 16.667 s | 75.31 | 17.376 s / 72.24 MiB/s |

HF was 1.93x faster in this single test. It used new Hub/Xet cache directories, `force_download=True`, public `token=False`, default adaptive Xet concurrency, and no high-performance flag. Drive used a fresh destination with four 128 MiB range workers. Both wrote to local Colab disk. Source DriveFS/kernel caches were uncontrolled because the file had been read during prior restore; fresh destinations do not prove cold network reads. HF CDN cache state was also uncontrolled. This is one practical method comparison, not a universal service-speed guarantee or equal-concurrency experiment. Xet 1.7 uses adaptive concurrency; the obsolete range-concurrency environment variable was deliberately not set, consistent with [official documentation](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables).

The [machine-readable receipt](transfer_benchmark.json) separates transfer and hash-verification times. The benchmark source is preserved with the private result archive; downloaded duplicate weight payloads are excluded from that archive.

## Earlier staging measurements, different conditions

Initial CPU-Colab HF staging used curl with three simultaneous files, and its recorded per-file elapsed time includes SHA256 verification: Star policy about23.8 MiB/s, T5 about43.7 MiB/s, CLIP about42.6 MiB/s. Those historical rates are not the newer controlled single-file Xet test.

Earlier DriveFS probes measured70.2 MiB/s for one512 MiB range and165.0 MiB/s aggregate for four distinct512 MiB ranges. These may include cache effects. The full G4 restore moved about74.53 GiB in1053 seconds including range verification (about72.5 MiB/s); extraction increased total materialization to1119 seconds. Upload speed from append6, Drive commit delays and authentication/setup time are different measurements and should not be treated as Colab download throughput.

For subsequent deployments, fetch public frozen files directly from pinned HF revisions and keep the custom prefix/adapter and verified environment bundles in private Drive. Stage large downloads on CPU as the user requested; do not hold a GPU idle through them.
