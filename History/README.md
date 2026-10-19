# Target trajectory memory

Current approved fallback is **目标轨迹记忆**, not measured motion history.
The measured-pose diagnostics and their limitations remain in `Results/history/`.
See `docs/history_design.md` and `docs/decision_log.md` for the contract and automatic rules.

- `target_memory.py`, `prepare_targets.py`: current-relative executed arm targets at offsets 3…30, clean-only normalization and strict per-episode buffers.
- `memory.py`: 70,336-parameter zero-output residual encoder, explicit whole-branch bypass.
- `integration.patch`, `training.py`: expert state-token residual; separate synchronized AdamW/RNG, full DCP extra state and logging.
- `deterministic_moe.py`: inference-only fixed-order expert reduction; identical backend for all evaluation arms, pristine upstream files preserved.
- `identity_8k.py`: actual 8k fixed-noise full-action equality, baseline self-repeat and isolated MoE diagnostics.
- `export.py`: full DCP validation, exact inference export and history rank consistency.
- `evaluation/`: synchronous isolated sessions, executed-target capture, off/shuffle, frozen paired queues and bootstrap/McNemar reports.
- `train_watchdog.py`: own-process-only preregistered recovery, new timestamped attempts, resource/start-time guards.
- `resource_audit.py`: independent observer of this route's own GPU process lifetimes, with explicit sampling and coverage limits; no process control.

CPU verification in an existing PyTorch/SciPy environment:

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s History/tests -v
```

Real GPU/model/simulator acceptance is documented separately; CPU tests do not substitute for it. No randomized demonstrations enter training. No official executor, old result or another worktree is modified.
