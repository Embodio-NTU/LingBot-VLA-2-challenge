# PrismWAM-Star × LingBot VLM 融合拓扑重构：用 VLM 替换 depth expert 的 CLIP 端口

2026-10-24。对象是 `feature/prismwam-lingbot-vlm`。上一轮 S1 方案（下称 **v1 / `lora_residual_v1`**）在 depth expert 的 40 个 cross-attention 里给 VLM 另开一条 rank-32 k/v LoRA 残差，训练到 500+ updates。本文记录用消融数据定位的失效机制，以及据此做的拓扑修改（**v2 / `convex_replace_v2`**）、训练代码改动和正式 cotraining 配置。

本文数值全部来自实测，不是推断。来源：`Results/evaluation/prismwam-ablation-step100-20261024/`（20 fixture × 2 seed × 11 condition，7 张 A100 分片，7/7 OK）与 `docs/prismwam_s1_regression_diagnosis.md`。

## 0. 比赛规则约束（决定了目标函数，不是可选项）

* 训练只能用 50 task clean release 数据，**没有真值 depth**。
* randomized 仅测试；训练不得调用环境取得额外监督。
* 冻结公开感知教师可作受限辅助目标，须披露来源与用法。
* 推理单一权重，无 per-task 路由。

因此 v1 与 v2 都是 **teacher depth（MoGe-2 → LingBot-Depth MDM）+ 带参数 per-view calibrator 作条件、只开 action loss**：`lambda_depth = 0`、`lambda_action = 1`。诊断用的 RoboTwin GT depth 配对帧**仅用于离线度量 teacher 误差，没有、也不得进入任何训练流程**。

## 1. 消融结果：CLIP 端口是空槽，T5 和 depth 分支承重

本批实测 seed 抖动 rms **0.0107 rad**（逐 fixture 0.0031–0.0218），所有 verdict 以它为分母；step900 的 0.014 只并列报出。偏离量 = 动作块 RMS（rad）。

| condition | 偏离 (rad) | 倍数 | 超线 fixture | 判定 |
| --- | --- | --- | --- | --- |
| `payload_all286` | 0.00000 | 0.00× | 0/20 | 接缝位等价（bit-identical） |
| `payload_lang_query88` | 0.00135 | 0.13× | — | — |
| `payload_query16` | 0.00137 | 0.13× | — | — |
| `payload_lang72` | 0.00133 | 0.12× | — | — |
| `payload_patch198` | 0.00135 | 0.13× | — | — |
| `vlm_off` | 0.00134 | 0.12× | — | — |
| `t5_empty` | 0.05775 | 5.38× | 18/20 | **LOAD_BEARING** |
| `t5_empty_vlm_off` | 0.05770 | 5.37× | 18/20 | **LOAD_BEARING** |
| `depth_zero` | 0.17987 | 16.75× | 20/20 | **LOAD_BEARING** |
| `depth_noise` | 0.10999 | 10.24× | 20/20 | **LOAD_BEARING** |
| `clip_off` | 0.00569 | **0.53×** | 1/20 | **NOT_LOAD_BEARING** |

三个结论直接决定了拓扑：

1. **CLIP 端口是空槽。** 把它整条置零只移动 0.53× 抖动，20 个 fixture 里只有 1 个过线。这与论文一致：arXiv:2610.26564 描述的是 RGB/depth/action 链式注意力读同一个冻结 umT5 + proprio 上下文 `C`，**全文没有 CLIP encoder**，Table 3 的消融里也没有它。`clip_encoder` / 257×1280 `clip_fea` / `k_img`,`v_img` 是继承自 Wan 2.2 I2V 的残留管线，从未被描述或消融过。所以这个槽位既空闲、又类型正确（它就是"一串图像 token 经 cross-attention 进 depth expert"），交给 VLM 几乎没有代价。
2. **语言通道是 umT5 独占的。** `t5_empty` 5.38×，而 `t5_empty_vlm_off` 5.37× —— 抽掉 T5 之后再抽掉 VLM 几乎不再有任何变化，说明 VLM 当前对语言通道没有贡献。所以**不动 T5**。
3. **payload 子集实验在这个 ckpt 上无法回答。** 286 token 的各个子集（patch 198 / language 72 / query 16 / lang+query 88）彼此差异 < 0.00002 rad，因为整条 VLM 都只值 0.12×。要等到某个 ckpt 自己的 `vlm_off` 偏离 ≥ 2 × 0.0107 = 0.0214 rad，切分实验才值得 7 张 A100。

关于 depth 分支（16.75× / 10.24×）必须说清楚：分支确实携带信号，但 `lambda_depth = 0` 下没有任何东西监督这个信号对不对，所以高敏感度既可以解释成"世界模型有用"，也可以解释成"action expert 被一个无约束输入扰动"。**偏离量测不出这两者的区别**，需要一次有监督 depth 的训练才能区分。本次不假装解决它。

## 2. 根因：v1 的目标函数全局最小值就是"adapter 什么都不做"

v1 的注入是 `o(text + CLIP + 0.5·tanh(θ)·VLM)`，θ 是每层学出来的标量门。在 `lambda_depth = 0, lambda_action = 1, anchor_action = 1` 下：

* anchor 项"匹配原始 Star 在相同输入上的 action velocity"在 **门关闭时恰好为零**；
* 打开门只能让它变大。

所以 100 updates 后实测 `|0.5·tanh(θ)|` 最大 **0.0012**、`vlm_off` 只有 0.12×，不是优化失败，是优化器在正确地执行一个把 adapter 关掉的目标。**再多训练步数不会改变这一点。** 需要改的是拓扑和调度，不是算力。

另一个独立缺陷：上游 `ImageTextCrossAttention` 对 k 做 RMS 归一化但**不对 v 做**，所以无界的 v 侧 LoRA 可以自由膨胀。step900 实测 `‖vlm_v‖/‖v_img‖` 中位 **108.6**（22.2–225.7），而 k 路只有 1.46；门后注入 / 原始输出中位 19.2。

## 3. v2 拓扑：同一个冻结端口上的凸替换

```
out = text_attn + [ (1-g)·CLIP_attn + g·VLM_attn ]
```

两条路**走同一个冻结的 `k_img` / `v_img` / `norm_k_img`**。

| | v1 `lora_residual_v1` | v2 `convex_replace_v2` |
| --- | --- | --- |
| 可训练张量 | 202 | **42** |
| 可训练参数 | 29,492,520 | **3,278,120** |
| 其中 projection(2560→1280) | 3,278,080 | 3,278,080 |
| 其中每层 | 40 × 655,361（θ + 4 个 LoRA 因子） | 40 × 1（标量 gate） |
| v 路膨胀 | 可能（实测 108.6×） | **构造上不可能** |

v 侧膨胀被删除而不是被运行时裁剪：既然 VLM 的 v 由与 CLIP 的 v 完全相同的算子产生，就没有第二条 v 路可以膨胀。26,214,440 个参数随之消失。

两个端口的数值尺度不同，所以 VLM 侧在进 attention 前按 **detached 的 per-example token RMS** 对齐到 CLIP 侧（`s1_port.rms_scale`，在 `img_emb` 之后的 5120 维空间里算，FP32 累加）。它 detached，所以不构成一条新的梯度路径；它 per-example，所以 resume 不需要携带任何统计量。

**g = 0 时是逐位等价的**：`(1-0)·clip_out` 恰好是 `clip_out`，`0·vlm_out` 是 ±0，`x + (-0.0) == x`，且 `torch.equal` 比较值而非符号位。所以 `s1_train.py` 既有的 `zero_gate_stochastic_noise_exact` 断言（零门前向必须逐位等于 release 的可微核心）继续成立。

## 4. 怎么让模型学会用一条它本来不用的分支

这是本次修改的核心，由四件事共同构成，缺一件都会退回第 2 节的失效模式。

1. **强制、非学习的 gain 调度。** `g` 是优化器 update 的确定性函数（`s1_port.scheduled_gain`：`gate_start_updates` 之前为 0，然后 `gate_ramp_updates` 步线性升到 `gate_target`）。端口是否打开**不由优化器决定**。因为它是 update 的纯函数，resume 和改变 world size 时都是重建而非读档。
2. **只学一个有界的偏移。** 每层仍有一个标量 `gate`，但它只贡献 `gate_offset · tanh(gate)`，合成后 `clamp(0,1)`。取 `gate_target = 0.9`、`gate_offset = 0.1`，最终有效 gain 落在 **[0.8, 1.0]**：允许逐层回退，但**永远关不掉**，而且不贴 clamp 边界、门的梯度不死（见 `test_effective_gain_is_differentiable_at_the_closed_gate`）。
3. **重新解释 anchor。** 一旦 adapter 不能空转，`anchor_action` 就从"抑制器"变成**免费的蒸馏目标**——"让 VLM 经这个端口的行为像 CLIP 经这个端口的行为"。所以它从 1.0 降到 **0.5**，而不是降到 0：降到 0 会同时丢掉唯一一个把新端口拉回 Star 已知工作点的约束。
4. **既有的 `clip_drop = 0.5` 不用改。** 在 g = 1 时 `(1-g)·clip_out = 0`，与 `clip_keep` 无关，所以这个 dropout 自动从"第三个分布"变成"对部署条件的暴露"。

## 5. 500-update v1 ckpt 的拆分与重组

`PrismWAMPort/s1_regraft.py`：verify 一个 committed elastic checkpoint，从 FP32 optimizer masters 里取出**只有两个**能跨拓扑存活的张量 —— `projection.weight` / `projection.bias`（3,278,080 参数）。它们原样转移，因为 `projection` 是逐 prefix token 应用、不含任何位置或逐层参数，在两种端口下含义相同。

被丢弃的 200 个张量（40 × `theta` + 40 × 4 个 LoRA 因子 = 26,214,440 参数）在 v2 下**没有对应物**。

丢掉了多少功能是**测出来的，不是断言的**：receipt 报告 ckpt 里实际存在的 v1 有效增益 `|0.5·tanh(θ)|` 的 min/max/median。step100 时这个最大值是 0.0012、`vlm_off` 只有 0.12×，即被丢弃的张量几乎什么都没做。跑真实的 500-update ckpt 后应先读这几个数字再决定是否相信这次 warm start。

这是**新 run 的初始条件，不是 resume**：Adam 一二阶矩、sampler cursor、LR 调度、gate 调度全部从零开始，provenance 也不同，所以旧 checkpoint store 不可能与新 run 混淆。`--init-from` 在 `s1_elastic_train.py` 里与 `--resume` 互斥，并且在 `ElasticOptimizer` 构造**之前**执行，这样 FP32 masters 是从嫁接值建立的，而不是建立后被覆盖。

## 6. 训练配置（`PrismWAMPort/s1_config_port_v2.json`）

| 项 | v1 `fix_b1`（在跑） | v2 `port_v2` | 理由 |
| --- | --- | --- | --- |
| `topology` | `lora_residual_v1` | `convex_replace_v2` | 第 3 节 |
| `gate_target` | — | 0.9 | 第 4 节 |
| `gate_offset` | — | 0.1 | 有效 gain ∈ [0.8,1.0] |
| `gate_ramp_updates` | — | 150 | 占 horizon 的 1/4 |
| `lora_bound` | 1.0 | 不适用 | 没有 LoRA 可裁 |
| `lambda_depth` | 0.0 | 0.0 | 无真值 depth（第 0 节） |
| `lambda_action` | 1.0 | 1.0 | |
| `anchor_action` | 1.0 | **0.5** | 从抑制器变蒸馏目标 |
| `total_updates` | 3000 | **600** | 剩余训练时间 |
| `warmup_updates` | 200 | 50 | 随 horizon 等比 |
| `min_lr` | 2e-5 | 1e-5 | |
| dropout | clip .5 / text .2 / edge .3 / style .5 / photo 1.0 | 不变 | |

`total_updates = 600` 是**一个新 run 的 horizon 选择**，不是把既有 LR 周期截断（遵守 AGENTS.md"停止步数与学习率周期分离"）。

所有新增 `S1Config` 字段都进了 `OBJECTIVE_DEFAULTS`，所以 `fix_b1` 的 `as_dict()` 逐字节不变 —— 正在跑的 v1 run 的 provenance、checkpoint 身份和可 resume 性未被触碰（`test_legacy_provenance_bytes_are_unchanged_by_the_new_fields`）。

## 7. 代码改动

| 文件 | 改动 |
| --- | --- |
| `s1_port.py`（新） | gain 调度、凸混合、RMS 对齐、`GateControl`、可训练集与 on-disk format 常量；不 import prismwam，可在无整栈的机器上单测 |
| `adapter.py` | `MixedImageCrossAttention`；`DepthAdapter` 按 topology 装配并校验声明的可训练集；v2 `save`/`load`；`load_projection` |
| `s1_logic.py` | 5 个新 config 字段 + 校验 + `gain_for_update`；扩展 `OBJECTIVE_DEFAULTS` |
| `s1_optim.py` | `checked_trainables` 的允许名单改为由 topology 推导 |
| `s1_elastic_train.py` | `--init-from`（与 `--resume` 互斥，在 optimizer 之前）；每个 update 前写入调度 gain；gain 进 jsonl 与 provenance |
| `s1_supervisor.py` | `--init-from` 透传，仅用于一个 run 的首次 attempt |
| `s1_monitor.py` / `s1_train.py` | 诊断改用 `gate_state` / `disable_vlm` / `apply_gate_state` / `effective_gains` |
| `s1_regraft.py`（新） | 第 5 节 |
| `s1_export_snapshot.py`（新） | 仓内的 eval snapshot 生产者（原导出器在 git-ignored 的 `Operations/` 下），导出后用真实的 `verify_snapshot` 自检，含逐位 master 比对 |
| `evaluation/{,c2r500_gt/}verify_snapshot.py` | `expected` 与参数数按 topology 分派；v1 仍是 29,492,520；v2 要求 `topology`/`gain`/`gate_offset` 并校验 gain 等于配置的 `gate_target` |
| `evaluation/{,c2r500_gt/}s1_eval_policy.py` | 按 snapshot 的 topology 构造 adapter 并恢复 gain（原来靠 `lora_bound` 是否存在来推断行为，对 v2 会静默跑错） |

单测：`test_s1_port.py`（29）、`test_s1_regraft.py`（9）、`test_s1_export_snapshot.py`（8），在 conda 环境 `AntiDataGen`（torch 2.7.0+cu128）下 CPU 运行全绿；既有 prismwam-free 套件 115 passed，2 个失败是本机环境既有（无 `prismwam`、本机 python 无 `os.pidfd_open`），在干净树上同样复现。

## 8. 没有做的事

* **`lambda_depth` 仍为 0。** 一个"尺度无关的 depth 损失"无法按先前设想实现：flow 的目标是 `scheduler.training_target(clean, noise, t)`，在**隐空间**；逐视角闭式尺度是米制深度空间的构造，不能平移过去。诚实的选项是已经在用的 per-view sidecar 标定，加上一个饱和掩码（teacher 在腕部视角 1.5 m 截断饱和率 24.3%，GT 是 0.00%）—— 后者需要新的空间掩码管线。这是下一个杠杆，而不是悄悄加进来的东西。
* **Port B**（depth expert 内有界的语言残差，T5 不动）未测，故意推迟，这样 Port A 的效果仍然可归因。
* **payload 切分实验**（214 vs 286 token）要等门真的连上：判据是某个 ckpt 自己的 `dev(vlm_off) ≥ 2 × 0.0107 = 0.0214 rad`。
* **target-depth VAE latent cache**（28.13 s/update，精确未增广缓存 ≈ 85.4 GiB）是剩下最大的训练算力削减项，未实现。
