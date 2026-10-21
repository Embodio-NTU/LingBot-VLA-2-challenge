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
