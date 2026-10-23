# Team evaluation utilities

Reproduce the **checkpoint 500 / simulator GT-depth / C2R randomized-unseen**
evaluation using the same policy and RoboTwin rollout code as the current run.
This is an exploratory 50-task × 10-valid-episode experiment, **not an official
contest evaluation or a claim of eligibility**. Estimated-depth results are a
separate experiment; never combine their denominators with this run.

The entrypoint is `utilities/eval/evaluate.py`. The byte-identical policy and
rollout implementation live in `PrismWAMPort/evaluation/c2r500_gt/`.
These tools do not allocate cloud resources, authenticate, mount Drive, release
runtimes, or connect to production training machines. Your own runtime and
private asset access must already be available.

## What teammates need

- A fresh Linux/Colab container with an RTX PRO 6000 Blackwell (tested G4),
  **at least 72 GiB free VRAM**, about 180 GB host RAM and 200 GB local disk.
  Observed GT evaluation uses about 65 GiB total GPU memory. A100-40GB/4090 do
  not fit this unchanged-precision deployment. Other architectures have not
  passed this package's compiled-kernel/renderer acceptance checks.
- The team's **private environment archive and custom10500 prefix**, plus the
  **immutable step-500 snapshot**. The owner must grant access through the
  existing private sharing flow. Repository access alone does not grant it.
  No released official LingBot checkpoint can replace the custom10500 prefix.
- Public frozen weights and simulator assets from pinned Hugging Face revisions.
  `frozen_assets500.json` gives every repository, revision, filename, byte count
  and SHA256. `private_assets.json` gives the exact private archive hashes.
- A separate CPU tools environment for staging, backup and auditing. The policy
  and simulator environments are restored from the tested archive, not upgraded
  in place. The archive includes Python3.10, policy Torch2.9.1+cu130, SM120
  FlashAttention/cuRobo, and isolated simulator dependencies/OIDN fixes.

The private folder called `evaluation_step15` supplies the reusable environment
and prefix archives; this does **not** select the step-15 adapter. Supply the
snapshot from `evaluation_step500/snapshot` separately. The adapter SHA256 must
be `7304d9a5763502ced33698b2307cc5e18f4a48611d4fd4649a1e2d66d8a469a3`.
Ask the evaluation owner for these two private directories if you lack access.
No new access grants, tokens, or public links are created by this utility.

## 1. Stage and verify on CPU

Run from the repository root on a CPU machine. Use your own paths below. The
public stage downloads from Hugging Face with three concurrent files and Xet;
it does not fall back to a slower Drive copy. Private files use an already
mounted folder or an already downloaded local directory.

```bash
python3 -m venv utilities/eval/.venv
utilities/eval/.venv/bin/pip install -r utilities/eval/requirements-tools.txt
export EVAL_CACHE=/absolute/local/path/team-eval-cache
utilities/eval/.venv/bin/python utilities/eval/evaluate.py stage-private \
  --cache "$EVAL_CACHE" \
  --private-dir /your/private/evaluation_step15 \
  --snapshot-dir /your/private/evaluation_step500/snapshot
utilities/eval/.venv/bin/python utilities/eval/evaluate.py stage-public \
  --cache "$EVAL_CACHE"
```

The private stage verifies the completion marker, every snapshot file, step and
adapter hash. Both stages recheck cached files and resume without redownloading
valid files. A corrupt file causes an explicit error; preserve/inspect it before
replacing it. Stage files on CPU before GPU allocation where practical. Transfer
the verified cache to the GPU runtime's **local disk** using your approved
private connection; do not keep a GPU idle through a slow Drive mount/transfer.
The cache contains private assets and must remain private. Keep it available
throughout evaluation because restored public weights link to that cache.

## 2. Restore a fresh runtime

The compiled environment contains absolute paths and **must** be restored at
`/content/prism_eval_s15`. `restore` refuses an existing directory, including a
partial attempt, to protect active runs and baselines. Do not run these setup
commands on either currently active owner-managed worker.

```bash
python3 utilities/eval/evaluate.py restore --cache "$EVAL_CACHE"
python3 utilities/eval/evaluate.py doctor
```

Restoration applies the verified environment patches in order, restores the
prefix and snapshot, installs the current GT wrappers, extracts simulator
assets, regenerates embodiment paths, and checks the checkpoint's pinned source
hashes. GPU preflight and full strict loading happen at launch. Presence of
files or a successful model load alone is not an end-to-end evaluation result.
The environment bundle also supplies the pinned upstream PrismWAM and RoboTwin
sources and custom10500 preprocessing package. `doctor` reports missing inputs.
A fresh GPU runtime still needs its normal drivers/system libraries; the
renderer preflight fails explicitly if these are unavailable.

## 3. Assign a disjoint shard and run

The committed master plan has exactly 500 slots. Shards 0/1/2/3 contain
170/170/80/80 slots. Have one coordinator assign each shard once; **do not run
extra copies of the current owner's active shards**. Keep the same snapshot,
source, action normalization and seed manifests on every teammate worker.

```bash
# Run in tmux or your existing supervised terminal. No automatic cloud release.
python3 utilities/eval/evaluate.py run --shard 0
# Optional deadline (UTC, explicit timezone): --deadline-utc 2026-10-24T00:00:00+00:00
```

The worker first checks actual VRAM and GPU renderer, then strict-loads the
frozen modules and all 202 adapter tensors. Each denoising call supplies LingBot
context/gates. History and caches reset per episode. There are three cameras,
five causal RGB history frames at stride4, ten joint denoising steps,
32×14 absolute actions at offset1, and 24 executed actions per replan.

GT depth is current camera-aligned simulator depth, millimetres → float32 metres,
then the upstream NaN/Inf handling and [0,1.5]m clipping. Camera order is head,
left wrist, right wrist. MoGe/Depth-MDM are omitted; the learned depth VAE and
joint depth/action denoiser remain loaded. No future observations are supplied.

Native policy failures/action limits count in the denominator. Only pre-policy
scene/expert rejections use a new seed, with the reason retained. Ambiguous or
post-action exceptions halt for review; restarting must not silently erase an
active attempt or turn a policy failure into a replacement seed. Historical
hash-bound recovery support is included, but this package does not distribute
or automatically install a recovery approval for a new run.

## 4. Incremental backups and progress

The controller writes `summary.json` and task archives to
`/content/prism_eval_s15/exports500gt` after every attempted episode. Local
exports on an ephemeral runtime are **not** a durable backup. On append or
another coordinator with existing SSH/rclone access, initialize a private
results directory and copy the seed manifests:

```bash
export EVAL_RUN=/absolute/private/path/team-run
mkdir -p "$EVAL_RUN"
cp PrismWAMPort/evaluation/c2r500_gt/{selection*,shard_manifest}.json "$EVAL_RUN/"
python3 utilities/eval/sync_results.py --shard 0 --run-dir "$EVAL_RUN" \
  --ssh /your/existing/ssh-wrapper --ssh-target root@colab \
  --remote gdrive:your-private-evaluation-folder
# If your existing rclone remote requires it, add --drive-root-folder-id YOUR_FOLDER_ID.
python3 PrismWAMPort/evaluation/c2r500_gt/show_progress.py --run-dir "$EVAL_RUN" --watch
```

`sync_results.py` is one bounded pass. Schedule it every60s in your own existing
supervisor; run one backup loop per worker. It hashes each downloaded archive,
checks remote MD5/size after private upload, and records freshness. Use an SSH
wrapper tied to the **existing** runtime, which refuses a missing/released
session; do not use a wrapper that silently allocates a replacement. The
scoreboard reads these receipts only, distinguishes 0/0 from 0/10, shows stale
sources, and keeps prechecks and runtime exceptions separate. The supplied
shard manifest records the current owner's two-worker assignment; update your
copy's `worker_batches` consistently if your team uses a different disjoint
assignment. Do not change task/slot/seed selections.

## 5. Collect, audit, then merge

After a shard is complete, on its runtime:

```bash
python3 utilities/eval/collect_results.py --destination /content/final_results.tar.gz
```

Transfer `final_results.tar.gz` and its sibling `final_results.tar.json` to your
coordinator's `$EVAL_RUN/results_backups/shard0/`, naming them
`final_results.tar.gz` and `final_receipt.json`, respectively. Collection
refuses active/incomplete runs and archives only evaluation evidence, not
weights or credentials. Then audit using the CPU tools environment:

```bash
utilities/eval/.venv/bin/python PrismWAMPort/evaluation/c2r500_gt/verify_shard500.py \
  --shard 0 --run-dir "$EVAL_RUN"
# Repeat for every assigned shard, then:
python3 PrismWAMPort/evaluation/c2r500_gt/merge_verified500.py --run-dir "$EVAL_RUN"
```

Audit checks archive hashes, exact seed/slot assignments, strict-load receipts,
finite action arrays, adapter-aware denoising, decoded videos and action/frame
counts. Merge refuses overlapping tasks/slots and requires exactly500 valid
policy episodes across all four audited shards. Report simulator rejections
and reviewed infrastructure attempts separately. Preserve verified results
before manually releasing your own runtime.

For sequential shards on one runtime, first collect and verify the finished
shard. Preserve its `results/`, `exports500gt/` and `selection.json` in a distinct
archive/directory before starting another shard; the launcher deliberately
refuses to switch the selection under an existing results directory. No
automatic destructive reset or allocation/release supervisor is provided.

## CPU validation

```bash
python3 -m unittest discover -s utilities/eval -p 'test_*.py'
utilities/eval/.venv/bin/python -m unittest discover \
  -s PrismWAMPort/evaluation/c2r500_gt -p 'test_*.py'
```

The policy/rollout bytes are those already exercised by the live GT workers.
The new portable staging/launch utilities are CPU-tested; a separate fresh
container deployment is still required before claiming teammate-specific GPU
acceptance. Existing owner-managed evaluations are not modified by publishing.
