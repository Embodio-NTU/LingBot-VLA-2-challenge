# PrismWAM-ported S1 step15: Colab native RoboTwin evaluation

The randomly selected `click_bell` task completed 20 randomized/unseen episodes:
16 successes and 4 failures (80%). Every episode reached native success or its
400-action limit; no episode was invalid and no runtime or action-validation
error occurred. One initial scene failed the expert feasibility check and was
replaced by the next predetermined seed before any policy execution. The
95% Wilson interval for this task-specific sample is 58.40–91.93%.

Ten randomized/unseen `hanging_mug` episodes and ten `open_microwave` episodes
were subsequently requested and are running. Their results must not be inferred
from `click_bell`; this report will be updated from their verified receipts.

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
