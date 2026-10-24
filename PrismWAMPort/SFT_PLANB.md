# Joint Star SFT after calibrated adapter checkpoint 500

This stage has a **new run ID and checkpoint format**. Do not point it at the
adapter run's output directory. It initializes from that run's completed
`checkpoint_00000500`, after its scheduled validation finishes. The original
run, checkpoint files, frozen weights and calibration cache remain intact.

The implementation requires real-model acceptance before a formal policy can
launch. CPU tests alone are not evidence that the configuration fits a GPU or
that the policy improves rollout performance. This is research code, not a
claim of competition eligibility.

## Modules and reference

| Canonical optimizer group | Modules | Parameters | Peak LR |
| --- | --- | ---: | ---: |
| action | Entire `action_expert` | 2,028,813,326 | 5e-6 |
| visual | Shared RGB/depth `blocks.31` through `blocks.38`, excluding adapters | 3,230,707,712 | 1e-6 |
| conditioning | Depth `text_embedding`, `time_embedding`, `time_projection`, `img_emb`; `proprio_encoder` | 240,321,280 | 1e-5 |
| adapter | Projection and adapters 0–38 | 28,837,159 | 5e-5 |
| **Total** | Alias-deduplicated registry | **5,528,679,477** | |

RGB and depth retain the same shared transformer block objects. The original
Star action expert still predicts the action-flow velocity. LingBot contributes
the frozen visual/language prefix. LingBot's action expert is not part of this
policy. T5, CLIP, both VAEs, remaining shared blocks, patch/output projections
and LingBot prefix stay frozen. Adapter 39 has no action path and stays frozen.

The teacher is **immutable original Star**, without VLM adapters. It shares
only frozen parameters and clones the 5,499,842,318 base parameters that SFT
will change (about 10.24 GiB at BF16). It does not follow student weights and
is not an EMA. Teacher proprio projection and RGB cache use teacher weights;
student proprio and RGB cache retain gradients. Teacher and student receive
the same flow noise/timesteps and observations; teacher omits the student-only
conditioning dropouts. Teacher evaluation uses `no_grad`.

The objective is scheduler-weighted masked action flow MSE ×1, original-Star
action velocity MSE ×1, and original-Star depth velocity MSE ×0.1. Estimated
depth flow supervision is ×0. These are velocity MSE terms, **not policy KL**.
Depth distillation is added when the shared world-model blocks are unfrozen to
limit drift without treating estimated future depth as ground truth.

All four LR groups warm up for 100 SFT updates, then cosine-decay to 20% of
their peaks at global update 3000. Existing adapter FP32 masters and Adam
moments continue from500; newly unfrozen base parameters start fresh Adam.
The global sampler and per-example ordinal RNG continue at cursor512000.
Parent incidental RNG state is restored at the same world size; changed-world
migration uses the existing deterministic elastic reseed while retaining all
per-example ordinal streams.
Logs record both global step and SFT-local step (global minus500).
The parent augmentation/dropout probabilities are retained at their completed
ramp: photo1, style0.5, CLIP0.5, text0.2, RGB→depth-edge0.3.

## Optimizer, resources and checkpoints

The optimizer replicates BF16 forward weights and shards FP32 masters/Adam
states by stable named ownership. It accumulates FP32 gradients and reduces
one tensor at a time to its owner, clips using the global norm, applies AdamW,
then broadcasts updated forward weights. No forward collectives are needed,
so uneven microbatch counts across 1–8 ranks do not require padded samples.
Each update uses exactly 1024 real samples with sample-sum/1024 weighting.

`sft_config_planb.json` initially requests microbatch4. At eight ranks that is
32 microbatches/rank; at four ranks it is64. Other world sizes use real B4/B1
tails. The minimum deployable world size is an acceptance result, not an
assumption; the supervisor waits if fewer than the policy's minimum GPUs are
idle. Validation is capped at four GPUs; formal training is capped at eight.

SFT checkpoints contain `state.pt`, named `optim_RANK.pt` shards and
`rng_RANK.pt`, plus owner/hash manifests and a completion marker. The format
is `planb_sft_sharded_v1`; adapter-only exporters/loaders intentionally reject
it. Checkpoints are resumable training state, not inference snapshots.
Frozen weights are not duplicated in each checkpoint. Reconstructing this
stage also requires the original frozen assets and the parent500 checkpoint
(including its frozen adapter39), original calibration receipt and pinned
source/dependencies.

Commit cadence remains every5 global updates. The newest checkpoint is kept;
25-step checkpoints are kept until a later100 milestone commits; all100
milestones remain. Writes are atomic and hash-verified. A fully initialized
optimizer checkpoint is approximately66.3 GB before metadata. Large
checkpoints and validation remain protected from normal collision yielding.
Ownership uses UID, run token and stable PID identity, not process titles.
Scheduled validation finishes before checkpoint-boundary expansion.

## Preparing and running

Use the existing validated Python environment and the pinned PrismWAM source
commit `db87a67bc0e23c2572224078fdb67daab4a58f3d`. Keep the same frozen LingBot
source package and `prefix10500` assets as the parent run. Set `PYTHONPATH`
to this `PrismWAMPort` directory and the established dependency paths.
Machine paths and credentials belong in local deployment files, never Git.

```bash
python test_sft_registry.py
python test_sft_sharding.py
python sft_prepare.py \
  --parent-checkpoint "$PARENT/checkpoint_00000500" \
  --parent-validation "$PARENT_VALIDATION500" --parent-run-id "$PARENT_RUN_ID" \
  --config "$CODE/sft_config_planb.json" --manifest "$CALIBRATED_MANIFEST" \
  --prefix-export "$PREFIX_EXPORT" --upstream-root "$PRISMWAM_SOURCE" \
  --frozen-source-root "$FROZEN_LINGBOT_SOURCE" \
  --purpose validation --min-gpus 1 --max-gpus 1 --out "$PROBE_POLICY"
python sft_supervisor.py \
  --root "$ASSET_ROOT" --manifest "$CALIBRATED_MANIFEST" \
  --prefix-export "$PREFIX_EXPORT" --config "$CODE/sft_config_planb.json" \
  --out "$NEW_PROBE_RUN" --lock-root "$GPU_LOCK_ROOT" \
  --policy "$PROBE_POLICY" --max-gpus 1 --updates 505 \
  --model-probe --max-restarts 0 --max-seconds 3600
```

The real-model probe checks zero-gate equivalence, complete finite gradients,
isolated RGB/proprio gradient paths, reference isolation and steady-state Adam
memory. It performs no optimizer updates. If a one-GPU probe does not fit, use
a new validation policy/run with a larger minimum, at most four; preserve the
failed receipt. Do not silently change microbatch or objectives.

Next run five real global1024 updates in a separate validation directory using
at most four GPUs. Resume that validation run with `--resume --verify-resume`
and a finite stopping update to test nonempty Adam and exact real-model
loss/gradient/target/reference replay. Verify frozen/reference invariance and
checkpoint manifests. Formal acceptance must include those receipts and the
exact source/config hashes, plus the measured minimum GPU count.

Only after acceptance, prepare a `--purpose formal --max-gpus 8` policy with
`--acceptance-receipt`, and start **another new output directory**, initialized
from original parent500 rather than the sanity run. Stop at global3000.
The parent run is not automatically resumed as a fallback.

`sft_monitor.py` provides persistent 30-minute health receipts and100-step
Drive backups into `sft_planb_parent500_<new_run_id>`. It verifies hash/count/size
and writes completion markers last. Supply the existing authorized Drive
parent and rclone binary through its arguments. `sft_wandb.py` uses an explicit
existing account/team/project and distinct `sft-<new_run_id>`; it publishes
committed, sample-weighted global metrics only, without weights or source.
Both services must use the new run ID and separate output directory.
