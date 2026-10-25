# Hard-stage clean sampler

`finetune_hard_p1p2_v6.yaml` uses the immutable `Training/data/hard_p1p2_v6/manifest.json`. The manifest references all 50×50 clean episodes, verifies episode boundaries and instruction hashes against the public clean manifests, and samples only clean frames. It contains no randomized examples.
