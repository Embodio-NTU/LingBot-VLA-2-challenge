# click_bell clean single-episode k comparison

Completed 2026-10-19 on a3/lyg2084. User explicitly chose clean for this run.

- Original8k, H50, k5/20/35/50, BF16, visionFA2, flow10, policyseed0. Same canonical clean scene seed0, episode slot0; demo_clean. Source7model shard hashes verified, strict1708tensor load.
- k35 succeeded at65steps/2inferences. k5/20/50 valid normal failures at400steps,80/20/8inferences respectively.
- Initial RGB/state exactly equal, first policy noise hash equal. First predicted actions not bit-identical: maximum absolute difference versus k5=[0,0.0059660701,0.0078568133,0.0078568133]; cause not isolated. This is one paired scene, not aggregate success-rate evidence.
- Videos960x240,H264,20fps; head/left/right panels; initial frame plus each action. k35 has66frames, others401frames. Full decode/frame/action-trace checks passed.
- Remote output `/var/tmp/chenyuhong/click-bell-clean-k-20261019-223449`. Sources and prior artifacts preserved; no shared-mount writes.
- ROG Windows `C:\Users\Public\Videos\LingBotVLA_click_bell_clean_8k_H50_20261019_223449` contains4MP4s, index.html synchronized player, verification.json, episode-results.json, case.json and README.txt. All4destination video SHA256/size checks match.
- Unit lingbot-click-bell-clean-k-20261019-223449.service ended success/MainPID0; GPUs1–4 returned to5MiB/0%. Existing GPU0 untouched.
- Local evidence plan.json,verification.json,delivery-verified.json,preview.png. No commit/push.
