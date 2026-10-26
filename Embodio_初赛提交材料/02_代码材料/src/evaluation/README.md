# Official evaluation adapter

This is a read-only adapter around the RoboTwin simulator and the verified LingBot deployment loader. The simulator, deployment model directory, tokenizer and evaluation environment are external. The explicit D16250 fallback entry is `bash ../../eval.sh --variant lingbot_d16250` -> `run_official.py`; it starts the policy server in `MODEL_ENV`, sources `RTC/sim_env.sh` for each simulator worker, and records 100 valid episodes per task/setting. `official_worker.py` is retained as a historical multi-GPU worker record and is not the submission entry.

The D step-16250 model is referenced by the external deployment label `depth_d_16250`; the checkpoint directory contains VERIFIED.json; the matching weight shards and index are supplied separately.

The evaluator does not modify RoboTwin task definitions or `check_success()`. `official_group.py` only prepares the official task configuration, calls the policy server, and writes per-episode audit records. The current inference protocol is combined, H=50, flow steps=10, k=35, BF16, vision FlashAttention2, beta=10, alpha=1, d=0, policy seed=0.
