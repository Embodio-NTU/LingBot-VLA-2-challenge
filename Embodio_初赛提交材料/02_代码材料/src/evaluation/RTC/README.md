# Combined RoboTwin adapter

The formal evaluation uses the read-only combined policy server with H=50, flow steps=10 and k=35. The model deployment directory, official `inference_policy.py`, tokenizer and RoboTwin installation remain outside Git. The selected external deployment label is `paired_control_16000`; the server checks its metadata before any episode is run.

`run_official.py` starts this server and runs every requested task in both clean and randomized settings. `RTC/` contains only transport, deterministic chunking/crossfade and metadata checks; it never reloads a checkpoint per episode or changes the official simulator executor.
