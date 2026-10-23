# Checkpoint 500 C2R with simulator GT depth

This is a separate, explicitly requested evaluation of checkpoint 500 using current simulator ground-truth depth. It retains the existing 50-task × 10-valid-episode randomized/unseen seed plan. It is an exploratory evaluation, not an official contest submission or a claim of eligibility.

The simulator returns camera-aligned depth in millimetres. The rollout converts it to float32 metres, preserves camera order (head, left wrist, right wrist), clips to 0–1.5 metres, and uses the existing depth mosaic and −1…1 normalization. Current GT depth is mandatory in the policy RPC; there is no estimated-depth fallback and no future depth input. MoGe and LingBot-Depth are not loaded. The learned depth VAE and joint depth/action denoiser remain active.

Checkpoint, custom10500 LingBot prefix, released action statistics, precision, causal history, ten adapter-aware denoising steps, 32×14 absolute action horizon and 24-action execution remain unchanged. `gt_protocol.json` pins the adapter and policy hashes. The training data and production training configuration are unchanged.

The previous estimated-depth run is preserved separately, including its interrupted attempt. Its completed outcomes never enter this run. The new result directory is `results/g4_step500_gt_c2r50x10_v1`. Pre-policy feasibility rejections retain their seeds and causes; normal policy failures count, and ambiguous runtime exceptions halt for review.

Copy these files into the existing verified evaluation root, using a disjoint selection shard as `selection.json`. The original compiled environments and frozen asset manifests are required. Run `run_c2r50.py --help` for the explicit root, output, selection, checkpoint and backup arguments. Runtime allocation and machine-specific supervisors are kept outside this portable source directory.

Validation: four CPU GT unit/shape tests, native task-lifecycle test, protocol seed/classification checks and six post-action exception guard tests passed. Actual RoboTwin GT preflight and the first end-to-end episode passed; this is not a final success-rate result.

GT depth sanitation follows the pinned upstream `RobotWinDepthVideoDataset._normalize_depth`: NaN/+Inf map to 1.5m, −Inf to 0m, followed by clipping to [0,1.5]m. Per-episode receipts count affected pixels. Unexpected shapes still halt. The original stricter wrapper stopped blocks_ranking_size seed1300000 after229 actions; that exception is preserved with unknown terminal outcome and a hash-bound same-seed recovery review. No policy outcome is silently replaced. Five CPU depth tests include exact output comparison against the upstream normalizer.

For portable CPU staging, fresh-container setup, launch and verified backups, see
[the team utilities](../../../utilities/eval/README.md). Machine-specific runtime
allocation and shutdown supervisors are intentionally not required.
