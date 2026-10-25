# B300 port v3 training and checkpoint handoff

Requested architecture: `f93bb658ceb4e342f510e113f382779f0e29918c`.
Tested training core: `6ded3eb1d34eadcf41d822ebccbda815c0639e25`.
Operations: `38e98d95802e9e65479c3cf0fb02a039a6b31a15`.
Published branch: `feature/b300-port-v3-20261025`.
This remains an experimental port, not a contest submission.

## Initialization and architecture

The requested revision's `s1_config_port_v3.README.md`, lines 3–5, prescribes
warm-starting from the **v2 run's final checkpoint**. It does not hard-code 405.
The verified final endpoint of B300 v2 run `3ce2917da08e4796a0cea9ba693bdb2e`
is checkpoint 405, cursor 414720. Its milestone 400 validation finished before
that run stopped. The old run and its source remain unchanged.

All 42 projection/gate tensors transfer exactly from FP32 masters, without a
BF16 round trip. Parent checkpoint manifest SHA256:
`d85d13a059106de1d342d708230cfd9983a2ffaec868240bc291e5ca7a8b3a63`.
Initializer SHA256:
`94855d6d285bda9aa740f706cd5e56428e9a7d245f0aca996b0000fe939efe1c`.
Original prefix10500 supplies the VLM weights. VLM705 and adapter500 are not
substituted. Optimizer, sampler and LR schedule start fresh for this new stage;
parent identity and step remain in immutable provenance.

V3 adds a channel affine transformation and rank-8 residual to each of four
segments: patch, language, current-depth queries and future-depth queries.
These act after the shared 2560→1280 projection and before frozen `img_emb` and
shared image K/V projections. Scale, shift and up factors start at zero; down
factors start random. The inherited projection and 40 gates are retained.
Scheduled gain starts and stays at 0.9, preserving the v2 function at update 0.

The actual trainable set is 721 VLM tensors / 4,466,656,768 parameters plus
46 adapter tensors / 3,370,280 parameters: **767 tensors / 4,470,027,048 total**.
All 721 VLM tensors received gradients in acceptance. Star/Wan, its action
expert, T5, CLIP, VAEs and input perturbation remain frozen. The VLM uses eval
mode with gradients enabled, as prescribed by the requested implementation.

## Objective and schedule

`s1_config_port_v3.json` specifies 600 new updates, global batch 1024 and
microbatch 1. Adapter peak LR is 1e-4, weight decay 0.01; VLM peak LR is 1e-5,
weight decay 0. Both groups use 50-update warmup and separate gradient clipping.

The objective is action flow loss with coefficient 1, depth velocity MSE anchor
with coefficient 0.5, and action velocity MSE anchor with coefficient 0.5 held
for 150 updates then cosine-decayed toward 0.1. Supervised depth flow loss is 0.
The anchors are neither KL nor GT depth supervision. They use an independent
no-grad original-Star pass with the same noise and timesteps. The calibrated
teacher-depth cache is unchanged.

Formal checkpoints follow the requested 25-update cadence, with one additional
startup checkpoint at update 5. Validation is scheduled every 100 updates.
Checkpoint writing plus scheduled validation stays protected before yielding or
expanding. The elastic supervisor uses only idle GPUs, at most eight, preserves
global batch 1024 and yields its own workers on foreign-process collisions.

## Acceptance evidence

42 CPU tests passed for sharding, corruption detection, optimizer recovery,
clipping, schedules, split/merge, upload exclusions and existing elastic behavior.
Six metrics-sidecar tests passed. The real-model probe passed exact v2/v3
initial prediction parity, independent frozen reference behavior and gradient
coverage. Residual down gradients correctly activate after the zero up factor
changes. Frozen-weight hashes stayed unchanged.

Five complete global-batch updates passed on four GPUs. Slowest-rank times were
396.867, 391.718, 393.159, 393.440 and 394.431 seconds; peak allocation was
141.853 GiB. Checkpoint 5 committed atomically and all workers exited with code 0.
CPU reconstruction matched every exported FP32 master exactly. The actual
trainer then resumed a separate restored copy on three GPUs: masters, nonempty
Adam moments and sampler matched, and two replays produced identical targets,
loss and gradients. Cursor remained 5120, no extra optimizer updates occurred,
and frozen weights remained unchanged. Acceptance is sealed before formal launch.

## Local resume versus remote inference

| Artifact | Acceptance checkpoint 5 size | Recovery guarantee |
| --- | ---: | --- |
| Full local split checkpoint | 53,646,478,332 bytes | Exact optimizer/scheduler/sampler recovery; saved rank RNG for same-world restart |
| Remote model-only package | 17,885,448,557 bytes | Exact trained VLM and adapter reconstruction; no optimizer or rank RNG recovery |

Local `port_v3_split_resume_v1` checkpoints contain FP32 `model_*.pt` and
`adam_*.pt` shards, `state_index.json`, runtime/sampler metadata, per-rank RNG,
SHA256/size manifests and an atomic `COMPLETE.json` marker. Cross-world restart
preserves the global sample cursor and per-example noise/augmentation convention;
incidental rank RNG is deterministically reseeded for the new world size.

Drive receives only model shards plus schedule/provenance, with one shared
`run_base` holding calibration and frozen-asset references. Adam shards and rank
RNG are excluded. The uploader rejects non-model files and payloads over 20 GiB,
checks local SHA256 and remote names/count/size/MD5, and writes completion last.
It refuses conflicting remote files. It never uploads all 53.6 GB in chunks.
Loss of local optimizer state would require a new optimizer run from recovered
weights; a model-only package is not advertised as resumable.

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

Merge reconstructs `adapter_model.pt` and `prefix_finetuned.pt` exactly, binds
the files together and preserves the saved gain. Evaluation must load both,
alongside the hash-pinned frozen Star and original prefix assets. Substituting
the original VLM for the trained VLM evaluates a different model. This acceptance
verifies weights and training behavior; it is not a simulator rollout result.

## Formal run

Run ID: `27d32e535ff94e5a961cc5d0bfed3520`. The supervisor launched at
2026-10-25 10:25 UTC in a new output directory, with all eight idle B300s selected.
The first five formal updates passed. Slowest-rank update times were 199.046,
195.816, 197.139, 194.293 and 192.972 seconds: median **195.816 seconds/update**.
Peak allocation was **141.847 GiB**. Checkpoint 5 is atomically committed and
hash-verified at cursor 5120; its full local size is 53,646,537,368 bytes and its
manifest SHA256 is
`8060b31f99d53afd210e5111098c63ba7e5cbb42ee06a7e874611609ea8f0ca3`.
At that speed, the remaining 595 updates need about 32.36 hours of update compute;
allow approximately 34 hours with saves and validation while eight GPUs remain
available. Collision-related pauses can extend that estimate.

The persistent services are `port-v3-27d32e53-monitor.service` and
`port-v3-27d32e53-wandb.service`. The monitor checks health every 30 minutes and
backs up each 100-update model-only milestone. The shared base is already verified
in the [separate Drive folder](https://drive.google.com/drive/folders/1kT4CGoMqFwccvTYDE4o-n9daQzLKj7z1).
The first step-100 model upload is not due yet. The
[private W&B run](https://wandb.ai/lingbot-challenge/lingbot-prismwam/runs/port-v3-27d32e535ff94e5a961cc5d0bfed3520)
has verified eight records through checkpoint 5, with no pending events at the
startup audit. It receives metrics and sanitized configuration only. Metrics are
committed after checkpoint boundaries and can therefore lag live training logs.

All eight GPU ranks display `Flexible training (stops upon any other process)`.
Ownership and yielding use run identity and PID checks, independent of that title.
No foreign GPU process was present at the final startup audit. Training remains
active toward update 600; monitoring handoff does not restart it.
