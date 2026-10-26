# Combined RoboTwin adapter

The formal evaluation uses the read-only combined policy server with H=50, flow steps=10 and k=35. The reviewed `inference_policy.py` and deployment configs are included in `../../../deployment/`; weights, tokenizer and RoboTwin installation are external. The selected deployment label is `paired_control_16000`; the entry validates the export before model loading and the worker checks server metadata before any episode.

`run_official.py` starts this server and runs every requested task in both clean and randomized settings. `RTC/` contains only transport, deterministic chunking/crossfade and metadata checks; it never reloads a checkpoint per episode or changes the official simulator executor.
