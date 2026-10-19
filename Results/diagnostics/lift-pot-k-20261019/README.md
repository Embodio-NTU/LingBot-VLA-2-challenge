# lift_pot random: H50, k5/20/35/50 single-episode video check

Completed 2026-10-19 on a3 / lyg2084. User requested four new episodes using original 8k, videos delivered to ROG Windows.

- Remote output: `/var/tmp/chenyuhong/lift-pot-k-20261019-220102` (node-local /var/tmp; no new shared mount output).
- Read-only source: `/mnt/cyh/lingbot_ablation_20261017_222248/k_valid_v2`. All seven 8k model shard SHA256 verified; strict loader: 1708 tensors.
- H=50, k=[5,20,35,50], BF16, vision FlashAttention2, flow10, scene seed1, policy seed0, demo_randomized, canonical lift_pot episode slot0.
- Same initial head/left/right RGB and joint state exactly; initial policy noise hashes equal. First predicted action blocks are not bit-identical: maximum absolute difference versus k5 is 0.0104406 (k20), 0.00868678 (k35), 0.00596607 (k50). Cause not isolated; retain this limitation in interpreting differences.
- All four valid episodes ended at step limit400, success0. Inference calls80/20/12/8. No runtime errors.
- Each video: H264,960x240,20fps,401frames (initial + one per action), panels head/left/right. Full decode/frame count and action-prefix trace checks passed. Video time is action-index playback, not physical wall time.
- Windows destination: `C:\Users\Public\Videos\LingBotVLA_lift_pot_8k_H50_20261019_220102`. Four MP4s plus index.html comparison player, verification.json, episode-results.json, case.json and README.txt. SHA256 and byte count of all four destination videos matched source.
- One shared session-isolated inference server on GPU1; simulators on GPUs1/2/3/4. Service `lingbot-lift-pot-k-20261019-220102.service` exited success; MainPID0, cgroup empty, GPUs1–4 back to5MiB/0%. Existing GPU0 process untouched.
- Initial preflight attempt at220011 stopped at idle guard before model or episodes because the just-completed render probe left GPU utilization8% in the sample. Its files/log remain. Successful new attempt220102 includes a5s settling delay.
- Initial Windows hash query hit local UTF-8 stderr decoding on PowerShell localized progress; transfer had completed. Repeated read-only hash query with progress disabled passed.

Local evidence: plan.json, verification.json, delivery-verified.json, preview.png. Remote retains all input chunks, action traces, scene snapshots, logs and videos. No commit or push.
