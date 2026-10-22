# Resumable, idle-only S1 supervisor

`s1_supervisor.py` is the separate elastic entrypoint. It preserves the existing
S1 model, data transforms, flow objective, optimizer hyperparameters and learning
rate horizon. It requires an explicit stopping update and invocation time budget;
it does not start an unbounded production run. The older four-rank launcher is
unchanged. See `evidence/elastic_20261023/` for the bounded acceptance receipts.

## Launch and requeue

Use the existing Python/runtime environment, with this directory alongside
`Augmentation/`. Set `PYTHONPATH` to the pinned PrismWAM source and runtime extras.
All paths below are caller-supplied; the full manifest must have 50 tasks with
45 clean training and 5 held-out episodes per task.

```sh
python s1_supervisor.py \
  --root "$SIM_ROOT" \
  --manifest "$FULL_APPROVED_MANIFEST" \
  --prefix-export "$PREFIX_EXPORT" \
  --out "$NEW_RUN_ROOT" --lock-root "$SHARED_GPU_LOCK_ROOT" \
  --config s1_config_elastic_b8.json \
  --updates "$STOP_UPDATE" --max-seconds "$TIME_BUDGET_SECONDS" \
  --max-gpus 8
```

`STOP_UPDATE` must be a positive multiple of five within the configured schedule.
`--max-seconds` includes waiting and startup; a healthy protected checkpoint or
evaluation drains before shutdown, so this is a soft wall-clock bound. A finite
`--phase-timeout` (default 3600 seconds) detects failed/hung phases. The default
restart limit is 20; exhausted retries stop with evidence and checkpoints intact.

Requeue the **same run root** with `--resume`, the same immutable configuration,
data, weights and source, and a stopping update beyond its latest checkpoint.
`--gpus UUID...` optionally restricts candidates. It is not a reservation.
The maximum is eight. Never use an existing experiment directory for a new run.

The approved configuration sets `vae_channels_last: true`. The default in
`S1Config` remains false for old configurations. The elastic worker passes the
flag explicitly to `S1Runtime`, and stores `runtime.vae_layout_receipt` including
the helper SHA256 and policy version in `base.json`. Mode, helper, source,
configuration, data or loaded frozen-weight changes reject resume. The VAE mode
changes BF16 kernel numerics, not architecture or registered weights. It is not
silently enabled for the old trainer or old checkpoints. The new JSON config is
specifically for the elastic entrypoint. There is no legacy-checkpoint migration.

## Exact batch size and progress

Each optimizer update draws **1024 distinct windows**, independent of GPU count.
One global sampler owns epoch, permutation, position and absolute ordinal. Rank
partitioning happens after the global batch is selected. Across epoch boundaries,
overlapping windows are postponed within the next permutation; no sample is
dropped and each complete epoch still visits every window once. This versions
the old sampler, which could repeat a window inside a boundary-crossing batch.

Ranks consume strided subsets, using only validated B8/B4/B1 encoder paths. For
example, three ranks receive 342/341/341 examples; five receive 205/205/205/205/204.
There are no dummy examples or empty forwards. Every local microbatch mean is
scaled by `world * real_samples / 1024`, accumulated in FP32, then the single
optimizer-boundary all-reduce divides by world size. Clipping, Adam and the LR
schedule follow that global mean. Ranks may have different forward counts because
there are no inter-rank forward/backward collectives. `config.accumulation` is
retained for compatibility with the optimizer configuration, not used to change
the effective global batch; the elastic wrapper cancels its legacy divisor.

Augmentation, dropout decisions and flow noise use explicit generators keyed by
global sample ordinal. CPU prefetch never crosses an optimizer update and is
drained before saving. The saved cursor counts completed optimizer updates,
not prefetched samples. A killed partial update is discarded and replayed.

Same-world restore preserves Python, NumPy, Torch CPU and the local CUDA RNG,
FP32 masters, Adam moments, schedule/update and sampler. Forward adapter weights
are exactly reconstructed by casting masters at a committed boundary; frozen
adapter submodules are never serialized. Cross-world restore preserves global
samples and per-example random semantics, but remaps incidental rank RNG with
an explicit deterministic seed. BF16 grouping and reduction order can change
numeric results across world sizes; cross-world bit identity is not promised.

## Checkpoints and retention

The dedicated run root contains an ownership marker and one immutable
`base.json` with model/data/config/source hashes and references. The frozen
30B-scale model and datasets are never copied into checkpoints. Frozen tensors
are streamed through a digest once per runtime generation, outside the hot loop.

Every **five optimizer updates**, rank0 writes one shared `state.pt`: FP32
masters, Adam/schedule progress, global sampler, and augmentation scheme version.
Each rank writes only its compact RNG state. A step0 checkpoint makes preemption
before update5 recoverable. There are no partial-gradient checkpoints.

Payloads are fsynced, inventoried by size/SHA256 in a manifest, marked complete,
verified, atomically renamed, and followed by an fsynced latest-pointer update.
Discovery verifies committed directories independently of that pointer, ignoring
pending/incomplete/corrupt checkpoints. A crash after rename but before updating
the pointer therefore still recovers the new checkpoint. Only trusted locally
generated checkpoints may be loaded; checksums are not a pickle security boundary.

After a new checkpoint is verified, retention keeps:

- The latest valid five-step checkpoint.
- Every 25-step milestone after the latest safely committed 100-step milestone.
- Every 100-step milestone, including the run's initial step0 state.

Examples: step80 keeps `{0,25,50,75,80}`; step100 keeps `{0,100}`; step105 keeps
`{0,100,105}`. Pruning checks ownership and payload integrity, never follows
symlink checkpoints, and never deletes the last valid checkpoint or base.
Unmarked experiments, invalid checkpoints and unfinished pending directories
are left untouched for investigation. There is no automatic failed-run cleanup.

For the actual-model step0 probe, the shared state was 118,048,233 bytes and one
rank RNG was 14,565 bytes. A populated 29,492,520-parameter FP32 master + two Adam
moment payload is approximately 354 MB plus sampler/metadata, independent of GPU
count; this latter figure is an estimate, not a full-S1 saved-Adam measurement.

## GPU ownership and protected phases

The supervisor polls actual GPU compute and graphics clients. A GPU is eligible
only with no clients, at most 8 MiB memory and zero reported utilization. It
debounces idle candidates, obtains the same UUID advisory locks as other S1
launchers, then rechecks processes immediately before launch. Advisory locks
cannot prevent an unrelated scheduler from starting a process later.

Each torchrun generation inherits a unique token. UID, token and stable kernel
PID identity identify all ranks, including torchrun's separate rank sessions.
Signals use pidfds to avoid PID reuse; no user-name/process-name heuristic or
unscoped `killpg` is used. Unknown/unreadable PIDs remain busy. On foreign work,
only this generation is stopped. The next launch selects available idle GPUs;
zero free GPUs means CPU-only waiting with no GPU allocation or held GPU locks.

A shared flock interlocks stop requests with checkpoint/evaluation entry. A
healthy protected phase defers the stop until it drains. Rank/launcher failure
or the explicit hung-phase watchdog allows cleanup of failed protected work.
At a committed checkpoint the worker waits for the supervisor's decision; newly
idle GPUs trigger a coordinated restart, never live world-size mutation. CUDA
groups terminate as a whole without waiting for a possibly broken collective.

GPU lock descriptors are inherited by the launcher. If the supervisor crashes,
requeue discovers its token-marked survivors (including the Popen/record-write
crash window), drains a protected phase, and stops only those survivors before
launching a new group. Stale PID text and stale lock files alone confer no
ownership. Kernel flock lifetime, not PID-file deletion, determines locks.

## Tests and limits

CPU tests cover all world sizes 1–8, epoch boundaries, exact1024 normalization,
prefetch/RNG replay, atomic-write fault points, checksum fallback, missing rank
files, retention, VAE-mode rejection, protected-phase interlocks, advisory locks,
and pidfd ownership with a surviving peer process.

The synthetic real-GPU tests execute actual NCCL/Adam updates: 1→3 resume at
step5, independent same-world 10→15 continuations, and simulated foreign-PID
preemption followed by 3→2→3 checkpoint-based expansion. The busy reading is
injected only into the test supervisor; no foreign workload is placed on a GPU.

`--model-probe` uses the actual S1 runtime and approved clean windows, saves a
step0 checkpoint, runs one B8 backward per rank, restores, and compares exact
loss/target/gradient replay. It discards the partial global update and performs
**zero optimizer updates**. It is a bounded integration probe, not evidence of
a full global1024 actual-model optimizer update, nonempty actual-model Adam
checkpoint, quality equivalence, or production throughput. No full S1 run was
started. Larger-world actual-model acceptance and full-run outcomes remain
unmeasured; their batching/normalization is covered by CPU and synthetic tests.
