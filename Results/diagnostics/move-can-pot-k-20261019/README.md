# move_can_pot random single-episode k comparison

Completed 2026-10-19 on a3/lyg2084, following the user's request to repeat the lift_pot test with move_can_pot.

- Original8k, H50, k5/20/35/50, BF16, visionFA2, flow10, policyseed0. Same canonical random scene seed0, episode slot0. Source model all7 shard hashes verified; strict load1708tensors.
- Four new valid episodes:400steps each, success0 each; inference calls80/20/12/8. All videos401frames,960x240,H264,20fps; panels head/left/right. Full decode and frame/action-count validation passed.
- Initial RGB/state exactly equal and first policy-noise hash equal. First predicted actions differ numerically: max absolute versus k5=[0,0.0147630572,0.0073815584,0.0073815584]. Cause not isolated; this limits interpretation as changing only k at a bitwise level.
- Remote output `/var/tmp/chenyuhong/move-can-pot-k-20261019-221919`. Original code/assets/models and prior lift_pot artifacts preserved. No shared-mount writes for this run.
- ROG Windows `C:\Users\Public\Videos\LingBotVLA_move_can_pot_8k_H50_20261019_221919`:4MP4s, index.html synchronized player, verification.json, episode-results.json, case.json, README.txt. All destination MP4 SHA256 and byte counts match.
- Service lingbot-move-can-pot-k-20261019-221919.service exited success/MainPID0; GPUs1–4 returned to5MiB and0% utilization. Existing GPU0 task untouched.
- preview-complete.png visually checked; earlier in-progress preview.png is empty because the encoder had not yet flushed the MP4 header. Final full-video decode passed.
- Local evidence plan.json, verification.json, delivery-verified.json. No commit or push.
