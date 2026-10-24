# New calibrated B300 run: checkpoint 100

Target **only** run `e75461d2d31c40319099263b3a7d6586`,
`checkpoint_00000100`, trained at commit
`cd2bc12c8a438a9db5781b8f8ed6428619e8e521`.
This is not an old-run checkpoint 100, 500 or 920.

**Publication status: exporter NOT EXECUTED/VALIDATED, new checkpoint GPU loading
and simulator evaluation NOT TESTED. Published immediately at user request.**
The live training source was not modified. Do not bypass failed provenance checks.

## Export on CPU

Use a trusted completed training checkpoint from the verified new-run backup.
`RUN_ROOT` must contain the original byte-for-byte `base.json` and
`checkpoint_00000100/{owner.json,manifest.json,COMPLETE.json,state.pt,rng_*.pt}`.
Also obtain the original calibrated-cache `completion.json`; its hash is recorded
in `base.json -> provenance.run_policy.calibration_receipt_sha256`.
Moving these files is supported; editing their contents is not.

In the existing new-run Drive backup, the original base is at
`run_base/base.json`. Place it beside `checkpoint_00000100/` in `RUN_ROOT`.
The calibration receipt is supplied separately at
`supporting_provenance/calibration_completion.json`; pass its downloaded path
to `--calibration-receipt`. Its contents were copied unchanged and readback
SHA256 verified as
`e163eeb2c4aaa5e10ef5a7d172d9a809689e12509887321076137a73ca860af4`.
This metadata-copy verification is **not** exporter execution or validation.
Private artifact links are distributed through the existing team handoff channel.

```bash
git clone --branch feature/b300-calibrated-eval-20261024 \
  git@github.com:Embodio-NTU/LingBot-VLA-2-challenge.git
cd LingBot-VLA-2-challenge
REPO="$PWD"
# Set these to local paths; output must not already exist.
RUN_ROOT=/path/to/restored/new-run
CALIBRATION_RECEIPT=/path/to/original/calibrated-cache/completion.json
SNAPSHOT=/path/to/new-run-step100-snapshot
python PrismWAMPort/evaluation/export_calibrated_checkpoint.py \
  --run-root "$RUN_ROOT" --step 100 \
  --calibration-receipt "$CALIBRATION_RECEIPT" --out "$SNAPSHOT"
```

The exporter verifies completed-checkpoint hashes, exact run/source/config identity,
calibration receipt, 202 FP32 master names/shapes/finiteness and the global cursor.
It emits an adapter-only snapshot with a completion marker written last. It does
not include optimizer state, frozen weights or training data. The input checkpoint
is resumable; the output snapshot is **inference-only**, not resumable training.
Original metadata can contain private local paths: keep snapshots outside Git.

## Frozen dependencies and evaluation layout

Use an isolated `EVAL_ROOT` following [README.md](README.md), with:

- `PrismWAMPort` pointing to this checkout's `PrismWAMPort` (all recorded training
  hashes remain unchanged; evaluation/export scripts are separate).
- Official `PrismWAM/src` pinned to `db87a67bc0e23c2572224078fdb67daab4a58f3d`.
- `reference/formal-10500-utils`: the original custom10500 deployment package,
  including model config, tokenizer, original training source and preprocessing.
- `prefix10500`: the original 726-tensor prefix export, **not** the official base
  LingBot checkpoint. Required manifest SHA256:
  `16eed99038b4f75bb65f66f7126a9424d53c4721bc07871c6f1f18f001c1bc20`.
- `weights`: frozen Star/T5/CLIP/VAEs at the exact revisions and SHA256 values in
  [frozen_assets.json](frozen_assets.json). Star policy SHA256:
  `bd9c95e04d760f06db040a4bc58b3752defdabd754ccc59e73fe3e25463d69bf`.
- `robotwin`: commit `13c3c47ff4312dd62484bcd51be034af55c062d1`, official assets,
  and an independently prepared simulator environment.

Existing policy environment reference: Python 3.10, PyTorch 2.9.1+cu130,
Transformers 4.57.3, compatible torchvision and FlashAttention; see the main
evaluation README for the separate SAPIEN/MPLib/cuRobo environment. GPU kernels
must match the teammate's hardware. Do not update a shared environment in place.
The existing all-resident policy loader requires at least 72 GiB free GPU memory;
this is its historical guard, not a new checkpoint-100 memory validation.

## Explicit GT-depth evaluation

This entry point evaluates checkpoint100 using simulator metric GT depth. It
loads the trained residual bound from the snapshot config (`lora_bound=1.0`).
GT depth is not multiplied by the teacher calibration scale. The calibrated
training provenance is retained, but this is a **GT-depth evaluation**, not an
RGB-only estimated-depth result.

Start the policy server on an explicitly allocated evaluation GPU:

```bash
EVAL_ROOT=/path/to/isolated/evaluation
POLICY_PY=/path/to/policy-env/bin/python
SIM_PY=/path/to/simulator-env/bin/python
PYTHONPATH="$REPO/PrismWAMPort/evaluation/c2r500_gt:$EVAL_ROOT/PrismWAMPort:$EVAL_ROOT/PrismWAM/src" \
  "$POLICY_PY" "$REPO/PrismWAMPort/evaluation/c2r500_gt/serve_s1_eval.py" \
  --root "$EVAL_ROOT" --snapshot "$SNAPSHOT" --expected-step 100 \
  --expected-run-id e75461d2d31c40319099263b3a7d6586 \
  --out "$EVAL_ROOT/results/new100_gt_policy" --port 18715 \
  --max-episodes 1 --max-chunks 100
```

In a second terminal, after `POLICY_READY`, with the same variables:

```bash
"$SIM_PY" "$REPO/PrismWAMPort/evaluation/c2r500_gt/run_robotwin_c2r.py" \
  --robotwin "$EVAL_ROOT/robotwin" --out "$EVAL_ROOT/results/new100_gt_episode" \
  --port 18715 --task adjust_bottle --config demo_clean --seed 100001
```

This bounded engineering runner reports expert feasibility attempts; it is not
the official 10,000-episode protocol. Preserve failures and raw action receipts.
The directory name `c2r500_gt` is historical; the explicit snapshot, run ID and
expected step above select **new-run step100**, with no old-weight fallback.

## Estimated-depth limitation

The repository includes the current scale calibrator in `s1_calibration.py` and
the raw-meter sidecar application in `s1_data.py`. Training applies
`plane_mode_smallest_v1` once to raw teacher depth, before clipping/normalization.
The historical estimated-depth server does **not** yet supply the per-view pose
metadata needed for this calibrated online path. Do not call its uncalibrated
output a matching new-run estimated-depth evaluation. A calibrated online
observation/calibration integration is still required; no GT-derived scale or
training-episode scale should be silently substituted for new evaluation scenes.

No weights, datasets, checkpoint contents or credentials are published here.
