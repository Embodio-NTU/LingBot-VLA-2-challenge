# Hard-stage clean sampler

`finetune_hard_p1p2_v6.yaml` uses the immutable `Training/data/hard_p1p2_v6/manifest.json`. The manifest selects 48 tasks × 50 episodes from the official 50×50 clean release, verifies episode boundaries and instruction hashes against the public clean manifests, and samples only clean frames. It contains no randomized examples.

Task priorities combine clean demonstration statistics with manual grouping by the task semantics in release `seen` instructions. The package supplies the fixed tiers, task probabilities and episode conditional probabilities. `validate.py` checks the clean dataset boundaries and instruction hashes; `sampler.py` applies the manifest directly. See the [manifest documentation](../data/hard_p1p2_v6/README.md) for the sampling formula and the bounded semantic balancing.
