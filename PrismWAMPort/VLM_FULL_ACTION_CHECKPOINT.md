# Full retained LingBot VLM, action-only stage after parent 500

This stage updates all 4,466,656,768 active retained prefix parameters. The
10,295 `flow.input_perturbation.*` parameters are inactive in the retained eval
forward and remain frozen. The native LingBot action expert is not retained.
Star/Wan/action expert, T5, CLIP, VAEs and the checkpoint 500 bridge stay frozen.
The sole objective is demonstration action flow matching (coefficient 1).
Depth flow, action/depth reference and KL objectives are absent. Depth-stream
inputs still use the parent's calibrated cache and normalization.

Parent run: `e75461d2d31c40319099263b3a7d6586`, checkpoint `00000500`.
Stage step zero is global step 500, sample cursor 512000. Fresh VLM Adam and
scheduler; no parent adapter optimizer state is inherited. The endpoint is
global step 3000. Language and prefix peak LR 5e-6, vision 1e-6; stage warmup 100,
then cosine decay to 20% of peak. Global batch 1024, initial microbatch 4.
These settings passed the bounded real-model acceptance described below.

## Resumable training checkpoint

`vft_checkpoint.py` is authoritative. Run owner/base format:
`vlm_full_action_sharded_v1`. Each run has its own UUID and directory.

- `base.json`: immutable provenance, source/dependency hashes, exact config,
  calibrated manifest/receipt hashes, parent provenance, frozen loaded-weight
  digest, trainable counts/groups, and `bridge_parent500_sha256`.
- `bridge_parent500.pt`: format `frozen_bridge_parent500_v1`, `state` maps the
  original adapter names to their runtime dtypes (BF16 projections/KV weights,
  FP32 scalar gates), plus parent receipt and bound 1.
  Keys: `projection.weight`, `projection.bias`, and for all 40 layers
  `layers.<i>.theta`, `layers.<i>.vlm_{k,v}.{a,b}.weight` (29,492,520 parameters).
  Layer39 is retained for exact architecture/state compatibility.
- `checkpoint_<global-step>/state.pt`: `step`, `vft_step=step-500`, `sampler`,
  `augmentation=per-global-ordinal-v1`, and `registry` mapping each canonical
  trainable name to `shape` and `group`.
- `optim_<rank>.pt`: format `vlm_named_adam_v1`; `update`, `rank`, `world`, exact
  `config`, `master`, `adam`, and `groups`. Masters are FP32. Each parameter is
  stored on exactly one owner rank. Adam maps names to `step`, `exp_avg`,
  `exp_avg_sq`; at stage zero its dictionaries are empty.
- `rng_<rank>.pt`: same-world exact RNG restore. Cross-world restart uses
  deterministic global sample ordinals and the recorded sampler cursor.
- `owner.json`, `manifest.json`, `COMPLETE.json`: run/step/world identity,
  file sizes/SHA256, base hash, and completion marker hash. Completion is atomic.

## Names and alias handling

Canonical VLM names are exactly `'prefix.' + name` from
`runtime.prefix.named_parameters()`, excluding `flow.input_perturbation.*`.
For example:
`prefix.flow.qwenvl_with_expert.qwenvl.model.language_model.layers.0...` and
`prefix.flow.qwenvl_with_expert.qwenvl.model.visual...`.
`vft_runtime.trainable_plan` verifies unique parameter identities. The checkpoint
registry, not a guessed generic Hugging Face naming conversion, is authoritative.
The actual registry contains 721 tensors: 4,022,468,096 language parameters,
415,347,712 vision parameters, and 28,840,960 internal prefix/query parameters.
CPU inspection confirms every registry name maps to the original retained prefix
export via `prefix.flow.` + original key with its leading `model.` removed. The
only five retained tensors outside this registry are `input_perturbation.*`.
This mapping applies to the retained prefix, not the removed native action expert.

The three optimizer groups are `language`, `vision`, `prefix`. Registry union
must equal the disjoint master-key union across all optimizer shards.

The original frozen prefix export has names rooted in `model.`. Do not assume
that stripping one string yields a complete full-policy state: retained wrapper
names, inactive parameters and excluded native action expert differ. Load the
exact retained runtime, then match `runtime.named` strictly. For inference,
copy FP32 masters to its BF16 parameters (the training forward uses that exact
cast), then freeze. Bridge names are relative to `runtime.adapter`.

The shared Star RGB/depth blocks are aliases in the frozen runtime; this stage
stores no Star updates. A full-package exporter must preserve shared semantics
and validate the pinned frozen assets independently rather than fabricate two
trained copies. Required frozen assets include Star policy, RGB/depth VAEs,
T5/CLIP, action statistics, original prefix inactive parameters, tokenizer and
preprocessing/config assets. Source/dependency hashes are mandatory provenance.

Training shards contain optimizer/RNG state and are not inference snapshots.
A new inference format must identify the trained full VLM plus frozen bridge;
never feed this stage to the adapter-only checkpoint100 exporter. The separate
evaluation worker owns standalone full-package merge/load/evaluation.

## Acceptance status

The immutable tested training code is commit
`bdaf4e449bbe6c808a35341e6a4605706ae754b1`; later commits on this branch may add
handoff documentation without changing its runtime source fingerprints.

All five CPU suites passed. The one-GPU real-model probe confirmed exact parent 500
prefix/depth/action predictions, all active VLM gradients finite, nonzero gradients
in all three groups, frozen-weight invariance, and no reference forward. It used
microbatch 4 with the complete Adam state allocated: 138.3 GiB peak allocated,
148.1 GiB reserved; one forward/backward took 4.79 seconds.

Five real global-batch 1024 updates passed on four GPUs, with 203.27 seconds median
per update and 123.01 GiB peak reserved. Checkpoint 505 committed. Its four optimizer
shards loaded on three GPUs, where all three ranks reproduced nonempty Adam
masters/moments, sampled targets, loss and gradients exactly at the new world size,
without additional updates. This does not claim bitwise-identical optimizer
trajectories across different world sizes. Frozen weights remained unchanged.
All 721 active tensors had finite gradients; actual FP32 masters and BF16 forward
weights changed in all three groups. Initial 200 fixed action cases matched the
parent exactly, and 100 post-update gate-off cases remained exact.

The fixed CLIP-kept/VLM-on action diagnostic changed from 0.004443051584894419 to
0.004451486013463182 after five warmup updates (+0.19%). These are correctness
checks and a small diagnostic, not evidence of improved rollout success.

The separate formal run `05b1d7974e7040dbaddcd2f6d424d6fb` was launched from the
original parent 500 with fresh VLM Adam/scheduler on eight idle B300s. Its objective
is action-only; the endpoint remains global step 3000. Validation checkpoint 505 belongs
to a separate validation run and must not be labeled as a formal checkpoint.
Formal checkpoint505 has now passed independent payload size/SHA256 and run/base
identity verification. Its manifest SHA256 is
`915804f64410e82973380a459278c42f9b457b01a3f77f53f85e3166b82cdb7c`.
The formal run reproduced all 200 initial held-out action cases exactly and matched
the accepted frozen-asset digest. Training continued after this checkpoint.

The first five eight-GPU updates measured 104.00 seconds median, with 116.36 GiB peak
reserved memory. Observed checkpoint-inclusive pace was 111.73 seconds per update,
projecting 77.4 hours remaining to global step 3000 at sustained eight-GPU availability;
future collisions and periodic validation can extend that estimate.
W&B training records through 505 were remotely verified. The separate initial
checkpoint500 Drive backup contained 20 files / 17,871,095,877 bytes, verified by local
SHA256 provenance, remote per-file MD5, exact inventory/size and marker readback;
its completion marker was uploaded last. The 30-minute status monitor and 100-step
milestone backup services are active, independently of GPU training.

Checkpoint505 is subject to the established rolling retention; its verification
receipt remains under `monitor/first_trained_checkpoint505.verified.json` after a
later checkpoint replaces it. All 100-step milestones are permanent.
