# Official RoboTwin dynamic evaluation

This directory contains the maintained scheduler for official LingBot/RoboTwin
campaigns. The older Operations/eval-* directories are immutable run records;
new campaigns should use this implementation.

The scheduler has three layers:

1. ledger.py is a local SQLite queue. It leases chunks atomically and stores
   accepted expert-valid seeds, tried seeds, attempt directories, and heartbeats.
2. dynamic_daemon.py is one remote GPU slot. It keeps one RTC policy server
   alive and accepts assignment JSON files through an atomic mailbox. It writes a
   heartbeat every five seconds, so simulator screening time does not look like
   a dead lease.
3. dynamic_scheduler.py polls all nodes in parallel. Any slot with capacity
   claims the largest remaining job. Finished attempts are merged by seed;
   failed attempts are isolated and requeued with a disjoint candidate range.
   Result polling is short (one second by default), while expensive idle-GPU
   launch checks run less often. Assignment uploads are concurrent, so a
   completed worker can be refilled without waiting for every other slot.

A job is split into chunks. The default chunk_size is 10 valid episodes and
seed_window is 256 candidate seeds. Each attempt gets a disjoint
[seed_start, seed_end) range, so two simulator workers cannot test the same
candidate seed. Invalid expert scenes are recorded but do not consume the valid
target.

## Configuration

Use one JSON file per campaign. Paths below are remote paths and must already
exist on the selected host (including the exported model and RoboTwin install).

~~~json
{
  "campaign_id": "control16000-dynamic",
  "ledger": "Results/evaluation/dynamic-16000/ledger.sqlite",
  "state_file": "Results/evaluation/dynamic-16000/state.json",
  "poll_seconds": 1,
  "launch_check_seconds": 15,
  "assignment_concurrency": 32,
  "nodes": [
    {
      "host": "pub-8",
      "root": "/var/tmp/lingbot-dynamic-16000-pubuser",
      "hostname": "lyg2098",
      "model_env": "/media/home/chenyuhong/lingbot/envs/lingbotvla",
      "sim_install": "/var/tmp/lingbot-eval67-20261016-pubuser",
      "deployment": "/var/tmp/lcoff-20261025T125115Z-pubuser/deployment",
      "code": "/var/tmp/lcoff-20261025T125115Z-pubuser/code",
      "source": "/var/tmp/lcoff-20261025T125115Z-pubuser/source",
      "source_tree": "Operations/eval-depth-ab-17500-18000-20261025/code",
      "base_deployment": "/var/tmp/lcoff-20261025T125115Z-pubuser/base-deployment",
      "base_deployment_tree": "Operations/eval-depth-ab-17500-18000-20261025/deployment",
      "tokenizer": "/media/home/chenyuhong/lingbot/models/Qwen3-VL-4B-Instruct-config",
      "cuda": "/media/home/chenyuhong/lingbot/envs/cuda128-build",
      "checkpoint": "paired_control_16000",
      "port_base": 45300,
      "gpus": [
        {"gpu": 1, "sim_workers": "auto", "auto_worker_cap": 5,
         "memory_per_worker_mb": 7000, "memory_reserve_mb": 8192},
        {"gpu": 2, "sim_workers": "auto", "auto_worker_cap": 5,
         "memory_per_worker_mb": 7000, "memory_reserve_mb": 8192}
      ]
    }
  ],
  "jobs": [
    {
      "job_id": "adjust_bottle.clean",
      "task": "adjust_bottle",
      "setting": "clean",
      "target": 100,
      "chunk_size": 10,
      "seed_window": 256,
      "skip_seeds": []
    }
  ]
}
~~~

`campaign_id` is included in the remote root and systemd unit names.  Keep it
unique for every campaign that may overlap in time; this prevents a later
campaign from reading another campaign's mailbox or stopping its daemons.
The configured `root` is therefore a parent directory; the scheduler creates
`root/campaign-<campaign_id>/` for its own slots.

When a host does not already have a reviewed inference source, set
`source_tree` and `base_deployment_tree` to local read-only snapshots.  Launch
staging copies those trees into the configured remote `source` and
`base_deployment` paths before export verification.  The campaign RTC wrapper
remains isolated under `code`, so a checkpoint alias cannot modify a shared
source checkout.

`server_workers` controls the number of policy servers on one physical GPU and
must remain one. `sim_workers` is the per-GPU upper bound for independent
RoboTwin group clients sharing that server. It may be an integer or `"auto"`.
With `"auto"`, the daemon uses a bounded cap of `auto_worker_cap` (5 by
default), then chooses the current worker count from live VRAM; this is the
recommended setting for mixed A100/A800 pools. `memory_per_worker_mb` is the
conservative VRAM budget for one additional simulator client, and
`memory_reserve_mb` is held back for the policy server, CUDA allocator, and
renderer. Every daemon samples `nvidia-smi` before accepting a mailbox item and
publishes a live `capacity`; the scheduler only fills the current capacity.
Thus a GPU that is busy at launch is skipped, a GPU with enough free memory can
run up to its cap, and a later memory increase stops new claims without killing
active clients. An invalid memory sample permits existing clients to finish but
admits no new work. Pending mailbox entries are also admitted only while live
capacity has room. Do not increase `server_workers` just because a second
simulator client is stable.

For a rolling daemon upgrade, point `drain_control_file` at a local JSON file
and write exact slot IDs such as `pub-8:gpu1:w0` into it. The coordinator
reloads this file during polling. Drained slots finish work already claimed
but receive no new assignments. Once their remote status reports `active: []`
and `pending: 0`, stop their named user-systemd units; the coordinator will
relaunch them from the staged daemon code. Confirm `daemon_protocol_version`
in their fresh heartbeat, then remove the slot IDs from the file to return
those GPUs to the queue. The file can be a JSON list or
`{ "drain_slots": [...] }`. `drain_slots` in the campaign JSON provides the
same behavior but requires a coordinator restart to change.

Start a campaign after checking GPU ownership:

~~~bash
python -m Evaluation.OfficialRoboTwin.dynamic_scheduler \
  --config path/to/campaign.json --launch
~~~

The command can be run under a user systemd service. It is safe to stop and
resume the scheduler because SQLite is the source of truth:

~~~bash
python -m Evaluation.OfficialRoboTwin.dynamic_scheduler \
  --config path/to/campaign.json
~~~

On resume, the coordinator verifies each remote `prepared.json` proof against
the configured checkpoint before it is allowed to relaunch an idle or failed
daemon. Hosts that do not have a matching proof remain untouched until an
explicit `--launch` stages them.

--once performs one poll/assignment pass. --stop stops only units named by
the supplied campaign configuration. Never reuse a remote root from another
campaign; each attempt has its own output directory.

## Concurrency qualification

probe_runner.py is a non-official smoke test. It starts one policy server and
runs valid episodes per independent simulator client, recording peak GPU
memory, wall time, p95 worker time, errors, and valid count. Run it on an
isolated idle GPU with several worker counts and compare:

- all clients complete without runtime/CUDA/renderer errors;
- valid count equals the requested count;
- no OOM or CUDA assert;
- peak memory stays below the device limit;
- episodes/hour and p95 wall time improve.

The current qualified profile is one policy server per GPU. On an
A100-SXM4-80GB, a 3-episode-per-worker stress sweep was stable at every tested
point: 1, 2, 3, and 5 workers produced 3, 6, 9, and 15 valid episodes, with
62.4, 103.9, 127.2, and 150.3 valid episodes/hour. Peak memory was 23,034,
28,788, 34,742, and 45,516 MiB respectively; all group processes exited
normally and runtime-error directories were empty. Five workers remained
faster than three and used only about 44.5 GiB of the 80 GiB card, so an A100
uses `sim_workers: "auto"` with `auto_worker_cap: 5`, `server_workers: 1`.

On an A800-SXM4-40GB, the paired one/two-worker smoke was stable at 44.6 and
74.8 valid episodes/hour, with a two-worker peak of about 28.7 GiB. Keep that
profile at `sim_workers: "auto"` with the same cap; live VRAM selects two
workers on this 40GB card. An unqualified device starts at one worker and runs
the paired smoke before increasing it.
Store smoke JSON under Operations/ or a campaign-specific results directory,
not in the official result denominator.

`--launch` stages the scripts and starts only configured GPUs that pass the
read-only idle check. A later scheduler poll can start a GPU that was busy at
launch time, so a completed task's slot can immediately receive the next
chunk. By default, a slot whose daemon reports `failed` or `stopped` is left
for explicit operator recovery. A campaign can enable `restart_failed_slots`
and bound retries with `max_daemon_launches`; only a locally confirmed
inactive unit and an idle GPU can be restarted. A transient SSH failure is
never treated as proof that its attempt is safe to duplicate.

The scheduler intentionally does not reclaim an attempt after one failed SSH
poll. A remote daemon must report failed/stopped, or its heartbeat must be
handled by an explicit operator recovery. This prevents duplicate episodes when
a control connection is temporarily unavailable.
