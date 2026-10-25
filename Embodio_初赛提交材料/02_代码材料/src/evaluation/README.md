# Official evaluation adapter

This is a read-only adapter around the RoboTwin simulator and the verified LingBot deployment loader. The simulator, deployment model directory, tokenizer and evaluation environment are external. `official_group.py` records 100 valid episodes per task/setting; `official_worker.py` starts one combined k=35 server and drains its assigned groups. `eval.sh` supplies the private run directory and GPU id.

The 16000 model is referenced by the external deployment label `paired_control_16000`; no checkpoint is included in Git.
