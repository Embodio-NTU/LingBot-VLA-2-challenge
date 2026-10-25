# B300 convex replacement runner

Architecture source: `3fdee339bf517cc491117b4a688be5642e298723` on
`feature/prismwam-lingbot-vlm`. This runner preserves that teammate topology and
objective. Operations changes are on `feature/b300-port-v2-20261024`.

## Architecture and initialization

LingBot prefix tokens (width 2560) enter a trainable 2560→1280 projection, the
frozen Star image embedding, masked RMS matching, then the same frozen image
K/V projections used by CLIP. In each depth block the cross-attention output is

`text_attention + (1-g)*CLIP_attention + g*VLM_attention`.

`g = clamp(schedule + 0.1*tanh(layer_gate), 0, 1)`. The schedule increases from
0 to 0.9 over 150 updates. A layer can close during the early ramp; after the
ramp the effective range is [0.8,1]. RGB history/VAE/Wan prefill, T5 and the
original Star action expert remain present. This does not remove all RGB or
text bypasses. It is not the earlier full-VLM training architecture.

Only 42 tensors / **3,278,120 parameters** train: projection weight and bias
(3,278,080) plus 40 scalar layer gates. LingBot language/vision, Star/Wan/action,
T5, CLIP, VAEs and proprio conditioning remain frozen. The former independent
VLM K/V LoRA modules are absent.

The reviewed objective is `action_flow + 0.5*action_anchor + 0.5*depth_anchor`.
Each anchor is scheduler-weighted velocity MSE to the original frozen Star,
using the same noisy sample and timestep with its normal conditioning restored.
There is no KL objective and no supervised depth-loss term. The calibrated
pseudo-depth cache still supplies noisy depth inputs; it is not genuine GT.
Zero anchor loss at zero gain does not prove a global minimum of the combined
action objective. Small fixture ablations do not establish that CLIP is
universally dispensable.

Formal initialization is the user-selected calibrated adapter checkpoint500,
run `e75461d2d31c40319099263b3a7d6586`, source state SHA256
`797ce6f7c19a713cdced2364026c0d57eef0549d6f7773b21150086957a5280d`.
Only `projection.weight` and `projection.bias` migrate. Their original FP32
values seed the optimizer masters directly; forward copies are BF16. All40
new gates are zero, and moments/sampler/LR/gain schedules are fresh. The
original frozen prefix10500 is retained. No old KV LoRA, gates or VLM705
weights are inherited. The regrafted payload SHA256 is
`44ff29e1ef4c6858ef4447cd768b0f9eb0d225e7cd0a73073df4bae59afa117e`.

The new run starts fresh Adam/sampler/schedules for 600 updates
with global batch1024. LR is 1e-4, 50-update warmup, cosine minimum1e-5. The
initialization receipt is immutable in `base.json` and survives resume without
reapplying the source projection. Validation uses at most4 idle GPUs; formal
elastic training at most8. Microbatch selection requires measured acceptance.

## Checkpoint and transport contract

`port_v2_split_resume_v1` stores these independent files at every five updates:

| File | Meaning | Approximate tensor bytes |
| --- | --- | --- |
| `adapter.pt` | FP32 masters, topology, exact scheduled gain and offset | 13.1MB |
| `optimizer.pt` | Named Adam mapping, moments, step and parameter groups | 26.2MB |
| `runtime.pt` | Config, update, microstep, sample cursor and augmentation convention | small |
| `rng_<rank>.pt` | Torch CPU/CUDA, Python and NumPy RNG | small |
| `owner.json`, `manifest.json`, `COMPLETE.json` | Run identity, SHA256/size inventory, final commit marker | small |

The checkpoint boundary represents the **next update/evaluation** schedule
position. At step100 the scheduled gain is 0.6, not the terminal 0.9. Export,
restore and resume validate this exact value; learned gate offsets also survive.
The terminal step600 has scheduled gain0.9. The runtime applies this boundary
gain before saving and before scheduled validation.

Checkpoint plus scheduled validation is one protected interval for collision
yielding and elastic expansion. No rank resumes training between the save and
its validation. Identity uses PID/start-time/UID and inherited run token, not
the visible process title. Global sample ordinals keep batch1024 valid across
world sizes, including sizes that do not divide1024.

The new run's Drive directory is `port_v2_<run_id>/`. `run_base/` is uploaded
once with the original calibration receipt, run policy, base metadata and
hash-pinned frozen-asset retrieval references. Every100-update checkpoint adds
only the compact files above. No frozen model weights, datasets or old full-VLM
checkpoints are uploaded by this tool. Payloads over50MiB are rejected.

Base and checkpoint manifests bind every payload by SHA256. Upload verifies
exact remote filenames/count/size/MD5 before writing the completion marker last.
Already-complete uploads are reverified; mismatched existing files are preserved
and cause an error. Partial uploads have no valid completion marker.

Example commands after a real run exists (paths are supplied by the operator):

```bash
python s1_split_bundle.py base --run "$RUN" --out "$STAGING/run_base" \
  --frozen-assets "$FROZEN_ASSETS_JSON"
python s1_split_bundle.py checkpoint --run "$RUN" \
  --checkpoint "$RUN/checkpoint_00000100" --out "$STAGING/checkpoint_00000100"
python s1_split_upload.py --base "$STAGING/run_base" \
  --checkpoint "$STAGING/checkpoint_00000100" --expected-run-id "$RUN_ID" \
  --rclone "$RCLONE" --drive-parent "$AUTHORIZED_DRIVE_PARENT" \
  --receipt "$STAGING/upload100.verified.json"
python s1_split_bundle.py restore --base "$DOWNLOADED/run_base" \
  --checkpoint "$DOWNLOADED/checkpoint_00000100" --out "$NEW_LOCAL_RUN"
```

Restore preserves exact checkpoint bytes and hash identity. Full remote recovery
also requires the pinned source, original Star release, prefix10500, tokenizer/
preprocessing assets and calibrated training dataset. These are external
dependencies, not included in the compact checkpoint. Current strict provenance
uses recorded absolute asset paths: recreate that layout before resume; the
restore tool does not silently rewrite paths or bypass hashes.

For inference only:

```bash
python s1_export_snapshot.py --run "$RUN" --checkpoint checkpoint_00000100 \
  --out "$NEW_SNAPSHOT"
```

This exports exact FP32 adapters and saved gain, with base/source provenance.
It requires frozen assets for inference and lacks optimizer/RNG state; it is
**not a resumable training checkpoint**. Model evaluation development follows
formal training stabilization. No rollout-success claim follows from CPU export
tests or the zero-update architecture probe.

## Acceptance gates

CPU tests cover byte-preserving split restore, bit-exact next Adam update,
missing/corrupt payload rejection, gate0/5/100/150/600 export, initialization
lineage, global1024 partitioning and protected lifecycle semantics. The real
one-GPU probe checks zero-gain release equivalence, independent no-grad teacher,
all42 finite gradients, projection gradient, frozen digest and memory/time on
clean training windows. It uses no evaluation fixtures and collects no expert
data. A subsequent bounded ≤4GPU five-update/save/resume acceptance is required
with the selected initializer before formal launch. CPU success alone does not
authorize claiming that GPU acceptance or formal training succeeded.

Completed 2026-10-24: 33 CPU split/elastic/validation tests and 3 CPU upload
protocol tests passed. The one-B300 zero-update probe exited0 with bit-exact
depth/action zero-gain parity, all42 finite/nonzero trainable gradients, a
gate-independent detached teacher and identical frozen hashes before/after:
`4887f7f13b97c0011b24c8c9d1595cdb784e0fca6006ad6292e0f10c31f43b0f`.
Microbatch4 encode/student/teacher/backward measured2.880 and2.598s, peak
allocated117.049GiB / reserved124.168GiB. These are two passes on the same
deterministic clean batch, not independent-dataset throughput or complete-update
speed. All GPU processes were released before the subsequent acceptance.

Completed 2026-10-25: projection500 acceptance ran five global1024 updates on
four B300s, microbatch4, with median153.151s/update and peak117.012GiB allocated.
All losses/gradients were finite and the frozen digest remained identical.
Checkpoint5 was43,425,196 bytes, with cursor5120 and saved scheduled gain0.03.
CPU split→restore preserved the exact checkpoint bytes, optimizer masters,
moments and sampler; inference export retained the exact weights and gain.
The actual immutable trainer then resumed the restored checkpoint on three
GPUs. All three ranks verified nonempty Adam state, repeated targets/losses/
gradient hashes and frozen-weight invariance without taking extra optimizer
updates. Fixed validation completed and checkpoint5 remained byte-identical.
Acceptance receipt SHA256:
`0b2c98ab750342f82323cd9609926955510ec657a8d3697e51f651b5b2711e23`.

Formal run `3ce2917da08e4796a0cea9ba693bdb2e` launched on eight idle B300s from
fresh projection500 initialization, not from acceptance checkpoint5. Its
immutable training commit is `499eda35cc059c37112e97ae9b44844d5254fa6d`, config
`s1_config_port_v2_b300_b4.json`; microbatch4 gives32 accumulation batches per
rank at world8. Initial validation and checkpoint0 completed. Updates1 and2
measured82.175s and77.075s, respectively; this is early throughput, not a
long-run estimate. The independent CPU monitor runs every1800s and uploads the
shared base once and compact checkpoints every100 updates. W&B is independently
selectable and was not activated at this initial startup handoff.
