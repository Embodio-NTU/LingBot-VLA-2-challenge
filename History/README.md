# Measured pose history (Stage A)

This package is isolated from the pristine upstream source and from other worktrees.
The approved contract is in `docs/history_design.md`. Stage B is gated on passing Stage A; the latest autonomous rules in
`docs/decision_log.md` supersede earlier review checkpoints. Nothing in this package launches substantive training.

- `memory.py`: current-relative/base-axis features, zero-output 70,336-parameter
  encoder, independent dropout decision, strict per-episode request contract.
- `validate_timescale.py`: official two-pass clean expert collection with external
  segment observers, then unchanged `take_action` replay. Collection is validation
  only. `--collected` reads a retained collection cache without collecting again.
- `run_timescale.sh`: explicit environment, fresh cache/output paths, chosen GPU.
- `summarize_clean_motion.py`: original clean motion distributions and a kinematic
  bell down/up estimate. These are not ground-truth contact/segment annotations.
- `clean_statistics.py`: all eligible original clean training frames; excludes raw
  final frame (no next target), warmup, and validation-only data. Logs pose hashes
  and manifest provenance; does not claim rehashing the entire image HDF5 files.

CPU tests (in an existing environment with PyTorch):

```bash
OMP_NUM_THREADS=2 python -m unittest History.tests.test_memory -v
```

The small encoder test verifies gradient startup at zero initialization. It is
**not** the required real-8k fixed-noise full-action identity test or distributed
optimizer/checkpoint acceptance test. Model/data/client integration and those
acceptance checks remain pending until the time-scale gate is resolved.

Online clients must append exactly one measured pose after each outer action and
use the current latest pose as reference. Call `acknowledge` only for successful
inference responses, and report the two counters plus fraction per episode.
`validate_request` is called only by history policies; controls need no history.
Explicit `off` diagnostics bypass deliberately; normal/shuffle cannot mask missing
fields after step30. The caller must supply its independently tracked step count.
