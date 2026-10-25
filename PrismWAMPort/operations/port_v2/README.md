# Port-v2 operational services

These scripts are separate from the immutable training module directory. They
never start or stop formal training. `install.py` requires the completed
`PASS_PORT_V2_ACCEPTANCE` receipt, matching config/source/calibration hashes and
adapter500 initialization. It creates distinct run-owned systemd user services
for thirty-minute monitoring/compact backup and metrics-only W&B logging.

`monitor.py` uses the verified `s1_split_upload` protocol and only uploads
100-update compact checkpoints. Its initial shared base contains recovery
references and calibration provenance. It has an exclusive run lock, records
self-health and stops when `monitor/STOP` exists. Systemd restarts failed
services; no independent hardware watchdog is claimed. It never changes GPU
processes or training state. The training supervisor alone owns collision
handling, protected save/evaluation intervals and elastic restart.

`wandb_logger.py` publishes sample-weighted, committed history from every rank.
It labels action flow, depth diagnostics and velocity-MSE anchors separately,
checks the weighted objective sum, and records the applied scheduled gain.
Retries retain the same W&B run and event ledger. Transient logging errors are
recorded locally without finishing an otherwise active W&B run as crashed.
Only existing credentials are used; no model, code or machine files are uploaded.

The acceptance-only `replay_controller.py` acquires three idle GPUs and invokes
`resume_probe.py` on the split-restored four-GPU checkpoint5. It compares
nonempty Adam/master/sampler state exactly, repeats a real partial forward and
backward after reloading, verifies exact targets/losses/gradients and leaves the
checkpoint at5. No optimizer update occurs during this replay. It is not a
throughput benchmark or substitute for the preceding five full1024-sample
updates.
