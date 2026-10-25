# B300 stage 3 integration

Requested architecture: `f93bb658ceb4e342f510e113f382779f0e29918c`.
Operations branch: `feature/b300-port-v3-20261025`. Experimental, not for contest
submission. The previous v2 run is stopped and is never modified in place.

## Initialization and scientific configuration

The parent is v2 run `3ce2917da08e4796a0cea9ba693bdb2e`, committed checkpoint405,
cursor414720. Milestone400 validation finished before the stop. All42 parent
projection/gate tensors migrate without a BF16 round trip; source checkpoint
manifest SHA256 is `d85d13a059106de1d342d708230cfd9983a2ffaec868240bc291e5ca7a8b3a63`.
Regraft SHA256 is `94855d6d285bda9aa740f706cd5e56428e9a7d245f0aca996b0000fe939efe1c`.
No v2 optimizer, sampler or schedule state is reused. Original prefix10500 is
retained as the VLM starting point. Neither the older full-VLM705 nor adapter500
is substituted for the requested parent.

V3 adds channel affine and rank8 residuals to the patch, language, current-depth
query and future-depth query segments after the shared2560→1280 projection.
Scale/shift/up start zero; down starts random. Projection and40 gates are kept,
and scheduled gain starts/stays0.9. The residual therefore initially preserves
the v2 function, while down gradients become active after up changes.

The real deployed prefix declares **721 tensors / 4,466,656,768 parameters**.
All721 received gradients in the bounded real-model probe. The adapter has
46 tensors /3,370,280 parameters: total **767 tensors /4,470,027,048**. This
actual count replaces the slightly different approximate count in the upstream
README. Star/Wan/action expert, T5, CLIP, VAEs and input perturbation stay frozen.
The VLM remains in eval mode, with gradients enabled for its declared parameters.

The unchanged requested objective is action flow1, supervised depth flow0,
original-Star depth-velocity anchor0.5, and action-velocity anchor0.5 for the
first150 updates then cosine decay to0.1. Anchors are MSE, not KL or GT depth
supervision. Both use an independent no-grad pass through the frozen original
Star on the same noise/timesteps. Teacher-depth cache calibration is unchanged.

Formal config is `s1_config_port_v3.json`:600 new updates, global1024,
microbatch1, adapter peakLR1e-4/weightdecay0.01, prefix peakLR1e-5/weightdecay0,
50-update warmup, separate gradient clipping for the two groups. Formal
checkpoint cadence follows the requested revision:25 updates, plus one early
checkpoint5 to establish resumability and committed startup metrics. Acceptance uses
the same scientific configuration with checkpoint cadence5, so a bounded
five-update save/resume check does not require25 full updates. Validation uses
at most4 idle GPUs; formal elastic training at most8, with constant global1024.

## Operational corrections

The integration retains source/calibration provenance, process ownership and
collision yielding. Checkpoint plus scheduled validation remains protected
before any restart/expansion decision. Warm-start provenance survives resume;
the exact FP32 carried weights seed masters directly. Gain and anchor schedule
are recorded at checkpoint boundaries, including terminal600, rather than
forcing the wrong schedule position during export. Cross-world resume preserves
the global sample cursor and per-example noise/augmentation convention.

## Split checkpoint and upload contract

Local `port_v3_split_resume_v1` checkpoints contain:

- `model_*.pt`: all FP32 trainable masters, sliced into256MiB tensor payloads.
- `adam_*.pt`: exact Adam moments and per-parameter steps.
- `state_index.json`, `runtime.pt`, per-rank RNG and SHA256/size manifest.
- `COMPLETE.json`: final atomic completion marker.

These are full local resume states, approximately53.6GB at this parameter count.
They are not one monolithic `state.pt`. Model values are not quantized or stored
as approximate differences. Retention and ownership checks apply to entire
atomic checkpoints. Existing checkpoints remain untouched.

The proposed remote milestone package is **inference-only**, about17.9GB:
model shards, runtime/schedule and source provenance, plus one shared `run_base`
containing the calibration receipt and frozen-asset references. It deliberately
omits Adam and rank RNG. It cannot provide exact remote training resume; loss of
the local resume state would require a new optimizer run from the recovered
model. The upload validator rejects Adam files and any payload over20GiB. It
verifies SHA256 locally, remote exact names/count/size/MD5, then writes the
completion marker last. It never overwrites conflicting remote files.

```bash
python s1_split_bundle.py base --run "$RUN" --out "$BASE" \
  --frozen-assets "$FROZEN_ASSETS_JSON"
python s1_v3_transport.py stage --run "$RUN" \
  --checkpoint "$RUN/checkpoint_00000100" --out "$PACKAGE"
python s1_v3_transport.py upload --base "$BASE" --package "$PACKAGE" \
  --rclone "$RCLONE" --drive-parent "$DRIVE_PARENT" \
  --expected-run-id "$RUN_ID" --receipt "$RECEIPT"
python s1_v3_transport.py merge --base "$DOWNLOADED_BASE" \
  --package "$DOWNLOADED_PACKAGE" --out "$SNAPSHOT"
```

Merge reconstructs `adapter_model.pt` plus `prefix_finetuned.pt` exactly. The
snapshot binds the two files and records the saved gain. The evaluator must load
both, as well as the hash-pinned frozen Star and original untrained prefix assets.
Using the original prefix in place of the trained prefix evaluates a different
model. Evaluation development is owned separately after formal stabilization.

## Evidence so far

CPU sharding, corruption, clipping, schedule, split/merge, optimizer exclusion,
elastic/lifecycle and v2 regression tests passed. The real one-GPU two-window
probe on commit `0d172e01939ae73fb21dc9432ab6436d395adc57` passed exact parent
payload/depth/action parity, original-Star reference independence, all declared
gradient coverage and frozen-weight invariance. Allocated peak141.383GiB;
single-window forward/backward/Adam measured2.803s then1.966s. These are probe
measurements, not global1024 throughput. All probe updates are discarded.
Full global1024 multi-GPU update/save/resume acceptance and formal launch are
still pending; this document makes no successful-training or rollout claim.
