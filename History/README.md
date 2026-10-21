# Target trajectory memory

The current v2 experiment is **目标轨迹记忆**, using shared URDF forward kinematics of executed drive targets.
The measured-pose diagnostics and their limitations remain in `Results/history/`.
See `docs/history_design.md` and `docs/decision_log.md` for the contract and automatic rules.

- `target_memory.py`, `kinematics.py`, `gripper.py`, `prepare_v2.py`: sparse offsets3/6/9/12/18/24/36/48/72/96,28 features per frame plus4 complete-prefix gripper clocks, per-offset clean normalization and strict validity.
- `memory.py`:239,394 v2 parameters; LayerNorm followed by independent state/action projections and gates initialized to0.05. The50 action tokens share one projection/gate; gate0 restores the baseline.
- `sampling.py`, `ambiguity.py`: identical resumable2.5× ambiguity-frame sampling in both arms. The older six-task3× configuration is retained for provenance and is not used by v2.
- `integration.patch`, `training.py`, `perturbations.py`: two FP32 residual additions; independent AdamW/RNG,20× base LR with50-step warmup,20% strict bypass, joint-space temporal perturbations, complete DCP state and logs.
- `deterministic_moe.py`: inference-only fixed-order expert reduction; identical backend for all evaluation arms, pristine upstream files preserved.
- `identity_8k.py`: actual 8k fixed-noise full-action equality, baseline self-repeat and isolated MoE diagnostics.
- `export.py`: full DCP validation, exact inference export and history rank consistency.
- `evaluation/`: synchronous isolated sessions, executed-target capture, off/shuffle, frozen paired queues and bootstrap/McNemar reports.
- `train_watchdog.py`: own-process-only preregistered recovery, new timestamped attempts, resource/start-time guards.
- `quick_pipeline.py`, `quick_report.py`: paired8k→9k1000-update experiment, fixed probes, C/diagnostics and measured jitter. Only a qualifying signal with the clean gate authorizes paired9k→12k; never use the legacy unconditional B→D controller for v2.
- `report_signal.py`, `report_v2_training.py`: legacy10k signal diagnosis, held-out information probe, per-offset scales, dual residual/gate/rounding curves and perturbation examples.
- `resource_audit.py`: independent observer of this route's own GPU process lifetimes, with explicit sampling and coverage limits; no process control.

CPU verification in an existing PyTorch/SciPy environment:

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s History/tests -v
```

Real GPU/model/simulator acceptance is documented separately; CPU tests do not substitute for it. No randomized demonstrations enter training. No official executor, old result or another worktree is modified.

## Reproduce the completed v2 1000-step experiment

Use `Training/configs/history_v2_8k.yaml` and `Training/configs/control_v2_8k.yaml` through the shared launcher. These profiles preserve the completed experiment: original full8k DCP →9k, saves at8.5k/9k, identical2.5× ambiguity sampling, seed42, global batch1024, Muon/BF16/compile and cosine horizon50000. The history arm adds20% strict bypass and independent AdamW at20× current base LR with50-step warmup and zero weight decay. `history_8k`/`control_8k` remain legacy profiles; their defaults do not describe this v2 run.

Set `HISTORY_SIDECARS` in the machine-local `LINGBOT_PATHS_FILE` to one common, immutable output of `python -m History.prepare_v2`. It must contain the clean `target_v2` normalization, FK metadata, target/valid/gripper arrays, `sampling.json` and `probes.json`. Both arms use this same sampling manifest; the control profile does not enable the history encoder. Sidecars, URDF, raw demonstrations and checkpoints remain outside Git. The launcher rejects legacy target statistics or six-task weighting for these profiles.

```bash
export LINGBOT_PATHS_FILE=/absolute/path/to/history-v2-paths.env
bash Training/launch.sh --profile history_v2_8k --run-dir /local/disk/history-v2-new
bash Training/launch.sh --profile control_v2_8k --run-dir /local/disk/control-v2-new
```

Run the two commands on separately allocated8-GPU workers after resource coordination, each with `RESUME_CHECKPOINT` set to the same original full8k DCP. For the accepted50-step split, add `--stop-step 8050`; continue in another fresh directory using the arm's own full8050 DCP and `--resume-step 8050`. This preserves the global1000-update budget. Do not execute both8-GPU commands on one occupied node.

The completed run used `history_8k`/`control_8k` plus explicit command-line overrides; these dedicated v2 profiles encode those effective settings, with machine paths parameterized. Configuration parity is recorded in `Results/history/main_integration_20261021/`. Offline fixed probes use `History.offline_probes` and `History.probe_watchdog` only after complete saves; the training process never runs them. Training/loss evidence and the two9k checkpoint paths are indexed in `Results/history/v2_loss_20261021_final/`.
