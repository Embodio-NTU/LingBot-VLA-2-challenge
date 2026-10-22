# PrismWAM-ported S1 step15: Colab native RoboTwin evaluation

The randomly selected `click_bell` task completed 20 randomized/unseen episodes:
16 successes and 4 failures (80%). Every episode reached native success or its
400-action limit; no episode was invalid and no runtime or action-validation
error occurred. One initial scene failed the expert feasibility check and was
replaced by the next predetermined seed before any policy execution. The
95% Wilson interval for this task-specific sample is 58.40–91.93%.

`hanging_mug` subsequently completed ten randomized/unseen episodes with six
successes (60%) and four native-limit failures. All ten videos and 243 action
chunks were verified; 16 expert-infeasible scenes were rejected before these
policy rollouts. `open_microwave` completed ten policy episodes with two successes
(20%) and eight native-limit failures; all ten videos and 598 predicted action
chunks were verified. One additional scene hit a native expert-planner assertion
before any policy action. Its unexecuted slot was resumed at the next seed within
the original ten-seed feasibility block; no completed policy failure was rerun.
The original error receipt remains preserved. The microwave Wilson 95% interval
is 5.67–50.98%.

This is an early step15 adapter and a small exploratory evaluation, not a
trained-model quality claim, official benchmark, or competition submission.
The custom10500 frozen LingBot prefix is preserved; it is not replaced by the
released official LingBot policy. There is no gate-off or later-checkpoint
comparison in this experiment.

## Fixed artifacts and runtime

- Adapter step15 SHA256:
  `6c68191bee580dfca30a27ea4531372291c0f5b5df02de7421438153333dad2d`.
- Committed source checkpoint state SHA256:
  `de4dba6c1c94989ca2df6214548c143e17eee965397e333ba801876c475b9ece`.
- Training source revision:
  `d15c2adbd46d39c4c44114aa431dc3dc67125d8d`; 19 source files and all 8
  immutable snapshot files verified before loading.
- Strict 202-tensor adapter load, matching the checkpoint's FP32 masters;
 726 custom-prefix tensors; strict 242-tensor T5 load; strict teacher loads.
- Custom10500 prefix manifest SHA256:
  `16eed99038b4f75bb65f66f7126a9424d53c4721bc07871c6f1f18f001c1bc20`.
  Verified prefix archive SHA256:
  `c49634ad25d44e6bfb206f13097a395cce61cb034509e02124fabd53e63608f8`.
- Official frozen assets and hashes:
  [manifest](../../../PrismWAMPort/evaluation/frozen_assets.json).
- RoboTwin revision `13c3c47ff4312dd62484bcd51be034af55c062d1`.
- NVIDIA RTX PRO6000 Blackwell Server Edition, 95.59 GiB VRAM, about 176.9 GiB
  host RAM; one task-owned Colab G4, 8.90 compute units/hour.
- Original precision, no quantization or offload. Isolated Python3.10.22,
  PyTorch2.9.1+cu130, Transformers4.57.3; native SAPIEN3.0.0b1 and cuRobo0.7.8.
  FlashAttention2.8.3.post2 compiled for SM120; OIDN2.3.3 enables native
  Blackwell denoising without changing rendering samples or scene settings.

## Protocol and evidence

The random draw and all 20 initial seeds were recorded before execution in
[the selection plan](../../../PrismWAMPort/evaluation/examples/click_bell_randomized20_step15.json).
Each slot permits up to three native expert-feasibility seeds. A failed policy
rollout is never replaced. Randomized environments and native unseen instruction
generation are used. The native task success check scores outcomes; simulator
depth, labels, future RGB and expert trajectories do not enter the policy.

Three RGB cameras, five causal history frames at stride 4, RGB-estimated depth,
32x14 absolute actions beginning at offset 1, 24 executed actions per replan,
ten joint depth/action denoising steps, and timestep 1000 RGB prefill are fixed.
History, instruction context and visual/VAE caches reset between all episodes.

For `click_bell`, all 116 saved 32x14 predictions were finite and all executed
arm commands passed native joint-limit checks. The native gripper interface
saturated 2391 individual gripper commands outside [0,1]; raw predictions were
preserved and passed unchanged to that interface. All 20 videos decoded fully
and frame counts matched executed actions. Failures were episodes 5, 12, 16, 20,
all reaching 400 actions without native success.

| Measured resource | `click_bell` 20-episode run |
| --- | ---: |
| Unique inference parameter storage, shared RGB/depth weights deduplicated |57.21 GiB |
| Strict model load time |31.27 s |
| Peak PyTorch allocated |59.28 GiB |
| Peak PyTorch reserved |59.69 GiB |
| Peak whole-GPU memory sampled every second, including simulator/context |68.13 GiB |
| Median 32-action replan |2.627 s |
| Mean 32-action replan |2.641 s |
| Total wall time including load, expert checks and scene startup |16 min37 s |

The preserved archive includes every video, raw action array, episode receipt,
policy receipt, full logs and GPU samples. Its SHA256 is
`56f2840f4ab37dfa051b7db346ec3482403d442d9403822a6e53d83097ab387a`.
It is stored privately at `evaluation_step15/results/click_bell20_results.tar.gz`
in the user's authorized Drive folder and on append6. No weights or videos are
committed to Git.

Compact evidence is in [the verified summary](click_bell_verified_summary.json),
[per-episode outcomes](click_bell_episodes.json), and
[strict loading/reset receipt](strict_load_and_episode_resets.json).
Reproduction and environment requirements are in the
[evaluation entrypoint documentation](../../../PrismWAMPort/evaluation/README.md).

Two earlier engineering `adjust_bottle` smoke episodes also succeeded:
clean/seen seed 100001 in 114 actions and randomized/unseen seed 100002 in 111.
They are separate from the requested 20-episode result and do not enter its
numerator or denominator. B300 training and its supervisor were untouched.


## Read-only adapter integration audit

The deployed wrapper matches the audited source hash and temporarily replaces
Star's `_predict_depth_action_noise` for every complete `infer_action` call.
Each replacement calls `adapter.predict_noise(..., vlm_payload=vlm)` using the
current frozen LingBot prefix; the hook is restored only after denoising.
All 116 recorded click_bell replans counted exactly ten adapted denoising calls
(1160 total). The 202 loaded adapter tensors passed exact dtype-cast comparison.

The inspected MoT dispatch preserves the appended VLM context/mask and invokes
all 40 installed gated depth cross-attention blocks per denoising call. Thus 400
gated depth branch evaluations per replan follow from source control flow;
there was no separate dynamic per-layer counter. RGB prefill intentionally uses
the unchanged two-item image/text context; the VLM branch is depth-only and
can influence action predictions through joint depth/action attention.

All 40 checkpoint gates are nonzero, but their effective `0.5*tanh(theta)`
values are only about ±3.02e-5 at step15. All 80 LoRA B tensors and the projection
are nonzero. This establishes adapter routing and checkpoint loading, not a
numerically measurable final-action difference under BF16 or improvement over
bare Star. No gate-off ablation, extra rollout, or active-process modification
was performed. Exact source hashes and recorded counters are in
[the routing audit](adapter_routing_audit.json).


## Completed followups and artifact preservation

| Task | Randomized/unseen successes | Native action limit | Verified action chunks |
| --- | ---: | ---: | ---: |
| click_bell, selected by recorded random draw |16/20 (80%) |400 |116 |
| hanging_mug |6/10 (60%) |900 |243 |
| open_microwave |2/10 (20%) |1500 |598 |

All 957 predicted action chunks were finite 32x14 arrays with exactly ten
adapter-aware denoising calls each. These three task-specific rates should not
be pooled into an all-task benchmark. Videos contain one pre-action frame per
executed action; native simulator checks, not a terminal screenshot, score
success. Microwave median replan latency was2.629 seconds; native gripper
saturation occurred for9347 individual commands, with raw outputs preserved.
No policy runtime or action-validation error occurred in the40 completed trials.
The separate prepolicy planner exception is recorded explicitly in
[its receipt](open_microwave_precheck_exceptions.json), alongside
[the microwave summary](open_microwave_verified_summary.json) and
[episode outcomes](open_microwave_episodes.json).

The final23,646,542-byte archive contains full raw results, all videos/actions,
logs, exact deployed wrappers, recovery code/plan, materialization receipts and
transfer benchmark evidence. SHA256:
`0f4a1e650e93c555fbd92143eba7d1e6f098b19e91ce46bff6b31f94aee9756d`.
Local SHA256 and private Drive server MD5/size matched. Private path:
`evaluation_step15/results/g4_final_results.tar.gz`. Duplicate benchmark weight
payloads and credentials are excluded. Historical unsuccessful engineering
startup attempts are retained separately and are not scored episodes.

Most frozen checkpoints are public, including the Star policy. The custom10500
prefix and step15 adapter remain private and required. A bounded same-file
transfer test after policy cleanup measured145.01 MiB/s from HF/Xet and75.31 MiB/s
from mounted Drive; both SHA256 hashes matched. See
[exact sources, methods and cache limitations](weight_sources_and_transfers.md).

The task-owned G4 was released at2026-10-22 23:14:58 UTC (07:14:58 Singapore),
after all requested experiments and preservation completed, under the user’s
explicit early-release exception. Colab confirmed zero active assignments and
0.00 compute units/hour; the now-unneeded task deadline timer was stopped.
