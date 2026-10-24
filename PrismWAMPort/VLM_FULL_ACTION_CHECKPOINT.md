# Full retained LingBot VLM, action-only stage after parent500

This stage updates all 4,466,656,768 active retained prefix parameters. The
10,295 `flow.input_perturbation.*` parameters are inactive in the retained eval
forward and remain frozen. The native LingBot action expert is not retained.
Star/Wan/action expert, T5, CLIP, VAEs and the checkpoint500 bridge stay frozen.
The sole objective is demonstration action flow matching (coefficient 1).
Depth flow, action/depth reference and KL objectives are absent. Depth-stream
inputs still use the parent's calibrated cache and normalization.

Parent run: `e75461d2d31c40319099263b3a7d6586`, checkpoint `00000500`.
Stage step zero is global step500, sample cursor512000. Fresh VLM Adam and
scheduler; no parent adapter optimizer state is inherited. The endpoint is
global3000. Language and prefix peak LR5e-6, vision1e-6; stage warmup100,
then cosine decay to20% of peak. Global batch1024, initial microbatch4.
These are candidate settings until real-model acceptance completes.

## Resumable training checkpoint

`vft_checkpoint.py` is authoritative. Run owner/base format:
`vlm_full_action_sharded_v1`. Each run has its own UUID and directory.

- `base.json`: immutable provenance, source/dependency hashes, exact config,
  calibrated manifest/receipt hashes, parent provenance, frozen loaded-weight
  digest, trainable counts/groups, and `bridge_parent500_sha256`.
- `bridge_parent500.pt`: format `frozen_bridge_parent500_v1`, `state` maps the
  original adapter names to their runtime dtypes (BF16 projections/KV weights,
  FP32 scalar gates), plus parent receipt and bound1.
  Keys: `projection.weight`, `projection.bias`, and for all40layers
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

CPU regression suites cover analytic projection gradients, patch-projection
numerical gradients, named Adam save/resume and3-to2resharding, ownership and
protected checkpoint controls, and sample-weighted global metrics. Real-model
prediction parity, active VLM gradients, frozen invariance, bounded updates and
resume, memory/speed remain launch gates. Presence of this code is not evidence
that formal training has launched.
