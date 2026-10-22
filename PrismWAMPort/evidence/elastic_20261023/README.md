# Bounded elastic acceptance

`acceptance.json` contains existing GPU receipts, source/base provenance and
checkpoint inventories. `cpu_tests.log` records **61 passing CPU tests**.

- Synthetic NCCL/Adam: resume 1→3 GPUs at update5; global batch1024 through update10.
- Two independent three-GPU continuations from update10 through update15:
  masters, Adam, schedule and sampler are exactly equal.
- Synthetic busy-PID fault: 3→2→3 GPUs, our group preempted during training,
  foreign test peer survived, resume from committed state, expansion after update5.
- Actual S1: one- and three-GPU step0 checkpoint restore with exact B8
  loss/target/FP32-gradient replay and unchanged frozen parameters.
- Approved VAE channels-last: three-GPU actual-S1 compact checkpoint and exact
  B8 restore/replay passed with explicit enabled flag, policy and helper hash.
- CPU fault injection covers partial writes, pre/post-rename interruptions,
  corruption, missing rank state, protected phases, ownership, retention, and
  world1–8 exact1024 gradient normalization. VAE-mode changes reject resume.

The first synthetic smoke exposed torchrun's separate rank sessions and was
stopped by the initial ownership implementation. The corrected token/UID/stable
PID implementation resumed its preserved step0 checkpoint successfully; the
failure remains in the receipts. Unknown PIDs are conservatively busy, including
brief driver records of exiting ranks; the final supervisor rechecks before
signalling. No other person's process was stopped.

Actual-model probes perform **zero optimizer updates**, discard partial global
batches, and do not establish full global1024 actual-model optimizer/Adam resume,
quality, or elastic throughput. Full updates/nonempty Adam were tested using the
synthetic GPU model. No full S1 training or unbounded run was started.

Final deployed code: `/data/jiarui/lingbot/s1_elastic_20261023_v2/PrismWAMPort`.
The default elastic config enables the user-approved VAE mode. Baseline source
includes performance integration `23611ff5b92809c3280ba072a666b137c5572e5d`.
Prior baseline receipts retain their original code/mode; no checkpoint
compatibility checks were bypassed to enable VAE channels-last.
