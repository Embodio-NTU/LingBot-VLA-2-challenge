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

需要说清楚一点，避免把这次修改说成省算力：**推理 FLOPs 一点没少，反而多了**。CLIP encoder 仍然要跑（RGB expert 读的就是它），VLM 两条 attention 现在都算（gain=0 时也算，否则门的导数会死）。少的是**可训练参数（9×）和表示冗余**，不是计算量。真正的算力杠杆在第 9 节。

## 4. 怎么让模型学会用一条它本来不用的分支

这是本次修改的核心，由四件事共同构成，缺一件都会退回第 2 节的失效模式。

1. **强制、非学习的 gain 调度。** `g` 是优化器 update 的确定性函数（`s1_port.scheduled_gain`：`gate_start_updates` 之前为 0，然后 `gate_ramp_updates` 步线性升到 `gate_target`）。端口是否打开**不由优化器决定**。因为它是 update 的纯函数，resume 和改变 world size 时都是重建而非读档。
2. **只学一个有界的偏移。** 每层仍有一个标量 `gate`，但它只贡献 `gate_offset · tanh(gate)`，合成后 `clamp(0,1)`。取 `gate_target = 0.9`、`gate_offset = 0.1`，最终有效 gain 落在 **[0.8, 1.0]**：允许逐层回退，但**永远关不掉**，而且不贴 clamp 边界、门的梯度不死（见 `test_effective_gain_is_differentiable_at_the_closed_gate`）。
3. **重新解释 anchor。** 一旦 adapter 不能空转，`anchor_action` 就从"抑制器"变成**免费的蒸馏目标**——"让 VLM 经这个端口的行为像 CLIP 经这个端口的行为"。所以它从 1.0 降到 **0.5**，而不是降到 0：降到 0 会同时丢掉唯一一个把新端口拉回 Star 已知工作点的约束。同理 `anchor_depth` 从 0 提到 **0.5**（第 5.4 节）。
4. **既有的 `clip_drop = 0.5` 不用改。** 在 g = 1 时 `(1-g)·clip_out = 0`，与 `clip_keep` 无关，所以这个 dropout 自动从"第三个分布"变成"对部署条件的暴露"。

## 5. 训练后的信息拓扑：两个模型各自的长处分别落在哪里

这一节是按 `d528719` 的代码逐行核对出来的，不是设计意图的复述。

### 5.1 三条流分别看到什么

| expert | 输入 | v2 之后是否改变 |
| --- | --- | --- |
| RGB `h_R` | CLIP(history 3 机位 mosaic) + umT5 + proprio | **完全不变** |
| depth `h_D` | umT5 + proprio + `[(1-g)·CLIP + g·VLM]` + 链式注意力读 `h_R` | 仅图像端口被替换 |
| action `h_A` | umT5 + proprio + 链式注意力读 `h_D` | **完全不变** |

RGB 侧不变是有代码保证的，不是约定：`predict_noise` 只把 VLM payload 追加到 `depth_pre['context']`，而 `MixedImageCrossAttention.forward` 在 `len(ctx) == 2` 时直接走 `super().forward`。RGB prefill（`_prefill_rgb`，在 `no_grad` 下算完进 `rgb_cache`）和 `star_reference` 的教师前向都落在这条分支上 —— 即使 `rgb_expert.blocks is video_expert.blocks`（同一批 block 对象被两条流共用），装了 adapter 的 block 对 RGB 流仍是逐位原样。

### 5.2 两个模型的长处是否都留住了

**PrismWAM-Star 的长处是链式注意力本身**：action expert 不直接看 RGB，必须经由 depth 的几何表示。论文 Table 3 量化了这条约束的价值 —— 让 action 直接观察 RGB 掉 6.05（RGB 随机化下掉 13.8）。v2 **没有碰这条链**：VLM 只能经 `h_D` 影响动作，这正是 Star 的设计意图，而不是对它的绕过。上一轮我一度想把 VLM 直接接进 action expert，那会直接废掉这条链，已被否掉。

**LingBot VLA 的长处是语言落地的视觉**：286 token 前缀里，语言 72 + query 16 在 Qwen3-VL 的因果 LM 里已经看过全部 patch，所以它们是**被指令调制过的**视觉摘要。Star 这一侧没有对应物：它的图像端口是一张三机位 mosaic 过 CLIP-H 的 257 token，纯视觉、与指令无交互；umT5 那一路则是纯文本、与像素无交互。**两种模态在 Star 内部第一次相遇是在 depth expert 的 cross-attention 里**，也就是说融合完全交给了那 40 层去自己完成。VLM 端口把"已经融合好"的表示直接送进同一个位置。

需要说实话的是**空间分辨率上的优势有限**：`s1_data.py` 把三个相机拼成 mosaic 再喂 Star，所以 CLIP 的 256 个 patch token 本来就覆盖了三个视角（含腕部），只是分辨率被 collage 摊薄。patch 198（三相机各 8×8 + 6 个边界 token）带来的增量主要是逐相机的独立网格而不是"Star 看不到腕部"。真正正交的是语言 grounding 和 depth query token 这两类。

**替换掉 CLIP 不等于丢掉 CLIP。** depth expert 仍然经链式注意力读 `h_R`，而 `h_R` 是用 CLIP 建的。所以 CLIP 的 history 语义**间接仍然到达 depth 流**，被删掉的只是"同一份全局特征再直接进 depth 一次"这个重复。这是本次替换在信息上成立的全部理由；如果 RGB 流也被改了，这句话就不成立。

### 5.3 调度与 dropout 是对齐的，不是各管各的

`decisions()` 里按同一个 `ramp(update)` 升起来的 `text_drop = 0.2`（抽掉 depth 的 umT5）与 `edge_drop = 0.3`（断掉 depth→RGB 边）各自制造一种"旧通路暂时不可用"的样本，而 `gate_ramp_updates = 150` 与 `ramp_updates = 150` 同步 —— 端口被强制打开的那段时间，恰好也是模型最需要找一条新通路的时间。`clip_drop = 0.5` 在 g→0.9 之后已接近恒等（见第 4 节第 4 点）。

### 5.4 审出来的问题与改法

1. **（已改）depth 世界模型同时无监督、无锚、且端口被换掉。** `lambda_depth = 0` 是规则逼出来的（无真值 depth），但原配置里 `anchor_depth` 也是 0，于是这条实测最承重的分支（`depth_zero` 16.75×、`depth_noise` 10.24×）在整个训练中**没有任何约束**。step900 的崩塌正是在 `lambda_depth = 0, anchor_depth = 0, anchor_action = 1` 下发生的 —— 光有 action anchor 经验上不足以当信赖域。改为 **`anchor_depth = 0.5`**：目标是冻结基座自己在相同噪声输入上的 depth velocity，**不涉及任何真值 depth，合规**；教师前向本来就为 action anchor 跑了，所以**零额外算力**。取 0.5 而不是 1.0 是因为 VLM 唯一的出口就是 depth 流，锚太紧会把新端口一起锁死；`lambda_action = 1` 仍是最大权重，且两个 anchor 项在门关闭时都从 0 起步。
2. **（已改）消融工具写死了 v1 的 `layer.theta`**，在 v2 ckpt 上会直接坏掉 —— 而那恰好是判断"端口到底连上没有"唯一的测量（判据：`dev(vlm_off) ≥ 2 × 0.0107 = 0.0214 rad`）。改为统一走 `GateControl` 的 `gate_state` / `apply_gate_state` / `disable_vlm`，并新增 v2 专属条件 `vlm_only`（gain 驱到 1.0），用来区分"剩下的 0.1 份 CLIP 还有用"和"端口已由 VLM 承担"。顺带修了一个隐患：原来每个 condition 不重置门状态，`vlm_off` 会泄漏进下一个 condition。
3. **（已改）`s1_monitor.evaluate` 算了 depth 偏离却不汇总。** 既然 depth 流无监督，它对原始 Star 的漂移就是世界模型是否还完好的唯一读数，现在与 `star_action_deviation_mean` 并列输出 `star_depth_deviation_mean`。
4. **（已改）`rms_scale` 把 padding 位算进了统计。** 前缀定长补到 286，pad 位的 decoder 激活非零但会被 attention mask 丢掉，拿它们参与幅度匹配是错的；现在只统计未被 mask 的 token。同时把注释改诚实：`img_emb` 的 `MLPProj` 首尾都是 LayerNorm，所以这个因子本来就该接近 1，它是保险而不是主要的尺度修正。

## 6. v1 ckpt 的拆分与重组（实际可用的是 step 190，不是 500）

`PrismWAMPort/s1_regraft.py`：verify 一个 committed elastic checkpoint，从 FP32 optimizer masters 里取出**只有两个**能跨拓扑存活的张量 —— `projection.weight` / `projection.bias`（3,278,080 参数）。它们原样转移，因为 `projection` 是逐 prefix token 应用、不含任何位置或逐层参数，在两种端口下含义相同。

被丢弃的 200 个张量（40 × `theta` + 40 × 4 个 LoRA 因子 = 26,214,440 参数）在 v2 下**没有对应物**。

丢掉了多少功能是**测出来的，不是断言的**：receipt 报告 ckpt 里实际存在的 v1 有效增益 `|0.5·tanh(θ)|` 的 min/max/median。step100 时这个最大值是 0.0012、`vlm_off` 只有 0.12×，即被丢弃的张量几乎什么都没做。嫁接前应先读这几个数字再决定是否相信这次 warm start。

**可用的 v1 ckpt 是 step 190，不是 500。** `/mnt/cyh/prismwam_s1_fix_b1_run_20261024` 的 `latest.json` 指向 `checkpoint_00000190`（每 25 步一存，最高 190），run 已于 2026-10-24 13:02:57 停止，当前全集群没有任何 s1 进程在跑。所以 `--init-from` 的目标是 `checkpoint_00000190`。嫁接流程本身不变（它读任意一个 committed ckpt 并报实测增益），但 step 190 离 step 100 只有 90 步，而 step 100 的实测有效增益最大值是 0.0012 —— **按这个趋势，warm start 搬过来的 `projection` 很可能几乎等价于随机初始化**，值不值得用由 receipt 的数字决定，不要预设。

这是**新 run 的初始条件，不是 resume**：Adam 一二阶矩、sampler cursor、LR 调度、gate 调度全部从零开始，provenance 也不同，所以旧 checkpoint store 不可能与新 run 混淆。`--init-from` 在 `s1_elastic_train.py` 里与 `--resume` 互斥，并且在 `ElasticOptimizer` 构造**之前**执行，这样 FP32 masters 是从嫁接值建立的，而不是建立后被覆盖。

## 7. 训练配置（`PrismWAMPort/s1_config_port_v2.json`）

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
| `anchor_depth` | 0.0 | **0.5** | 第 5.4 节：被替换端口所在的分支本身无监督 |
| `total_updates` | 3000 | **600** | 剩余训练时间 |
| `warmup_updates` | 200 | 50 | 随 horizon 等比 |
| `min_lr` | 2e-5 | 1e-5 | |
| dropout | clip .5 / text .2 / edge .3 / style .5 / photo 1.0 | 不变 | |

`total_updates = 600` 是**一个新 run 的 horizon 选择**，不是把既有 LR 周期截断（遵守 AGENTS.md"停止步数与学习率周期分离"）。

### 7.1 需要多少机器

**全局 batch 与机器数无关。** elastic 路径里 `GLOBAL_BATCH = 1024` 是写死的常量（`s1_elastic.py:21`，provenance 里也固定写 `'global_batch': 1024`），每个 optimizer update 取 1024 个窗口，再按 `positions[rank::world]` 切给各 rank。所以**加机器只买 wall-clock，不改变 batch size、不需要重调 LR**——这是选机器数时唯一需要确认的事，已确认。

吞吐实测（不是文档引用）：v1 run 的 checkpoint mtime 相邻间隔为 112.2 / 111.2 / 112.1 / 111.7 秒每 update（world 24，3 节点 × 8 × A100-80GB），即 **≈112 s/update**，折合 2.60 s/样本/rank（world 24 时最慢的 rank 拿 43 个样本）。按此线性外推 600 updates：

| 节点数 | world | 每 rank 样本 | s/update | 600 updates |
| --- | --- | --- | --- | --- |
| 2 | 16 | 64 | ~166 | ~27.7 h |
| 3 | 24 | 43 | **112（实测）** | **~18.7 h** |
| 4 | 32 | 32（整除，无长尾） | ~83 | **~13.9 h** |
| 5 | 40 | 26 | ~68 | ~11.3 h |

硬约束：**必须是 A100-80GB**。microbatch 1 峰值显存 71.4 GiB，40 GB 卡装不下（`docs/prismwam_s1_regression_fixes.md`：首次 11 节点启动即因此 OOM）。`partition_update` 对 world 没有整除要求（1..128，长尾按 microbatch=1 处理），所以**不满 8 卡的节点也能用**，world 取实际可用卡数即可。

，所以 `fix_b1` 的 `as_dict()` 逐字节不变 —— 正在跑的 v1 run 的 provenance、checkpoint 身份和可 resume 性未被触碰（`test_legacy_provenance_bytes_are_unchanged_by_the_new_fields`）。

## 8. 代码改动

| 文件 | 改动 |
| --- | --- |
| `s1_port.py`（新） | gain 调度、凸混合、RMS 对齐、`GateControl`、可训练集与 on-disk format 常量；不 import prismwam，可在无整栈的机器上单测 |
| `adapter.py` | `MixedImageCrossAttention`；`DepthAdapter` 按 topology 装配并校验声明的可训练集；v2 `save`/`load`；`load_projection` |
| `s1_logic.py` | 5 个新 config 字段 + 校验 + `gain_for_update`；扩展 `OBJECTIVE_DEFAULTS` |
| `s1_optim.py` | `checked_trainables` 的允许名单改为由 topology 推导 |
| `s1_elastic_train.py` | `--init-from`（与 `--resume` 互斥，在 optimizer 之前）；每个 update 前写入调度 gain；gain 进 jsonl 与 provenance |
| `s1_supervisor.py` | `--init-from` 透传，仅用于一个 run 的首次 attempt |
| `s1_monitor.py` / `s1_train.py` | 诊断改用 `gate_state` / `disable_vlm` / `apply_gate_state` / `effective_gains`；`evaluate` 增出 `star_depth_deviation_mean`（第 5.4 节第 3 条） |
| `evaluation/c2r500_gt/diagnose_vlm_ablations.py` | 门的读写全部经 `GateControl`（原来写死 v1 的 `layer.theta`）；每个 condition 从 snapshot 门态重新开始；v2 下多一个 `vlm_only`（gain=1.0）条件；report 记 `topology` / `scheduled_gain`（第 5.4 节第 2 条） |
| `s1_port.py` | 新增 `token_rms(x, mask)`，`rms_scale` 只统计未被 mask 的 token（第 5.4 节第 4 条） |
| `s1_regraft.py`（新） | 第 6 节 |
| `s1_export_snapshot.py`（新） | 仓内的 eval snapshot 生产者（原导出器在 git-ignored 的 `Operations/` 下），导出后用真实的 `verify_snapshot` 自检，含逐位 master 比对 |
| `evaluation/{,c2r500_gt/}verify_snapshot.py` | `expected` 与参数数按 topology 分派；v1 仍是 29,492,520；v2 要求 `topology`/`gain`/`gate_offset` 并校验 gain 等于配置的 `gate_target` |
| `evaluation/{,c2r500_gt/}s1_eval_policy.py` | 按 snapshot 的 topology 构造 adapter 并恢复 gain（原来靠 `lora_bound` 是否存在来推断行为，对 v2 会静默跑错） |

单测：`test_s1_port.py`（31）、`test_s1_regraft.py`（9）、`test_s1_export_snapshot.py`（8）、`evaluation/c2r500_gt/test_vlm_ablations.py`（17 passed / 3 skipped，缺 `lingbotvla` 源码时跳过前缀布局那几条），在 conda 环境 `AntiDataGen`（torch 2.7.0+cu128）下 CPU 运行全绿。整个 prismwam-free 套件 **158 passed / 3 skipped / 2 failed**；2 个失败是本机环境既有（无 `prismwam` 包、本机 python 无 `os.pidfd_open`），在干净树上同样复现，与本次改动无关。

消融 harness 的门处理现在用 adapter 真正的 `GateControl` 做测试（按文件路径加载 `s1_port.py`，因为该目录也会被单独部署到评测节点），两种 topology 都参数化跑一遍；另加一条回归测试，钉住"`vlm_off` 不会泄漏进下一个 condition"。

## 9. 没有做的事

* **`lambda_depth` 仍为 0。** 一个"尺度无关的 depth 损失"无法按先前设想实现：flow 的目标是 `scheduler.training_target(clean, noise, t)`，在**隐空间**；逐视角闭式尺度是米制深度空间的构造，不能平移过去。诚实的选项是已经在用的 per-view sidecar 标定，加上一个饱和掩码（teacher 在腕部视角 1.5 m 截断饱和率 24.3%，GT 是 0.00%）—— 后者需要新的空间掩码管线。这是下一个杠杆，而不是悄悄加进来的东西。
* **Port B**（depth expert 内有界的语言残差，T5 不动）未测，故意推迟，这样 Port A 的效果仍然可归因。
* **payload 切分实验**（214 vs 286 token）要等门真的连上：判据是某个 ckpt 自己的 `dev(vlm_off) ≥ 2 × 0.0107 = 0.0214 rad`。
* **target-depth VAE latent cache**（28.13 s/update，精确未增广缓存 ≈ 85.4 GiB）是剩下最大的训练算力削减项，未实现。

## 10. 下一阶段 v3（`segment_residual_v3`）：逐段残差 + 全量 VLM finetune

配置：`PrismWAMPort/s1_config_port_v3.json`，说明：`PrismWAMPort/s1_config_port_v3.README.md`。
它是 v2 的**续跑**，不是新实验：用 `s1_regraft.py --target segment_residual_v3` 从 v2 run 的末尾 checkpoint 造 `--init-from` payload。

### 10.1 为什么只加逐段残差，而不是换一套 mapping

那一个 2560→1280 的 `projection` 被无差别地施加在全部 286 个 prefix 位置上，但这些位置不是同一种 token：

| 段 | 位置 | 是什么 |
| --- | --- | --- |
| `patch` | 0..198 | 3 相机 × 8×8 ViT patch + 6 个边界 token |
| `language` | 198..270 | 指令 token（`tokenizer_max_length = 72`，右 padding 到定长） |
| `current_depth` | 270..278 | 当前深度 task query |
| `future_depth` | 278..286 | 未来深度 task query |

只有尾部 16 个位置携带 LingBot world model 的 physics 摘要，而不是语言或像素。段边界**在每个样本上都一样**（语言块定长右 padding），所以残差可以每段一行参数，而不必每 token 一行——这是整个方案可行的前提，不是巧合。

残差 = 逐通道 affine + 每段 rank-8 低秩：

```
residual_parameters(4, 1280, 8) = 4 · 1280 · (2 + 2·8) = 92,160
projection_parameters()         = 2560 · 1280 + 1280   = 3,278,080     （1/35.6）
```

**逐通道而不是每段一个标量**：冻结的 `img_emb` MLPProj 开头就是一个 LayerNorm，会把每段单一尺度归一化掉，但归一化不掉一个逐通道的方向改变。

### 10.2 "初始化时输出构造上恒等于现在"需要三件事同时成立

1. `residual.up` / `residual.shift` 初始化为 0，`residual.scale` 在 `1 +` 偏置之前为 0 ⇒ `segment_residual` **逐位**返回输入（IEEE 下 `x*1.0 == x`、`x+0.0 == x`、`(x@down)@0 == 0`）。这保住了 `s1_train.py` 的 `zero_gate_stochastic_noise_exact` 断言。
2. v2 → v3 的 regraft **什么都不丢**：projection 和 40 个 gate 逐位搬过去（v3 的可训练集是 v2 的超集）。
3. `gate_initial == gate_target == 0.9`。**这一条原本是个 bug**：`scheduled_gain` 原来总是从 0 起步，于是续跑的第 0 个 update 会去评估"纯 CLIP 的 Star"，那是另一个函数。为此给 `scheduled_gain` 加了 `initial` 参数、给 config 加了 `gate_initial` 字段（默认 0，且 keyed out of `as_dict`，所以在跑的 v2 run 的 provenance 字节与可 resume 性不变）。

`down` 是**随机**初始化的（`kaiming_uniform_`），只有 `up` 是 0。零初始化 LoRA 的梯度结构是：第 0 步只有 `scale`/`shift`/`up` 收到梯度，`down` 的梯度恒为 0；`up` 一旦离开 0，`down` 立刻被唤醒。两个因子都置 0 会是一条永久死掉的分支。

### 10.3 loss 怎么设置：只改一项，`anchor_action` 从常数改成有下限的衰减

| 项 | v2 | v3 | 理由 |
| --- | --- | --- | --- |
| `lambda_depth` | 0.0 | **0.0（不变）** | 规则约束，没有真值 depth，teacher-depth flow 项关掉 |
| `lambda_action` | 1.0 | **1.0（不变）** | |
| `anchor_depth` | 0.5 | **0.5（不变，且不衰减）** | `lambda_depth = 0` 时它是 depth world model **唯一**的约束；depth 又是实测最承重的分支（`depth_zero` = 16.75× seed jitter）；step900 正是在 `lambda_depth=0, anchor_depth=0` 下塌掉的 |
| `anchor_action` | 0.5 常数 | **0.5 → 0.1**（前 150 updates 满权重，之后 cosine 衰减） | 见下 |

**为什么只有 action anchor 要衰减。** prefix 冻结时，"用一个被强行打开的 VLM 端口复现原始 Star 的 action velocity"对 3.3e6 个 adapter 参数来说是**不可达**的目标，所以 `anchor_action = 0.5` 事实上只是个 trust region，取多大都无害。放开 4.47e9 个 prefix 参数之后这个目标**变成可达的了**，而达到它最便宜的路径是让 VLM 把自己的 286-token payload 调成"像 Star 当初用的那组 CLIP 特征"——也就是说，一个常数 anchor 现在在**付钱让 VLM 丢掉这个端口正是为之而开的语言接地**。所以：gain 还在变的窗口里（前 150 updates）保持满权重当 trust region，之后把 horizon 交给 `lambda_action`。

实现是 `s1_port.anchor_action_scale`，返回的是 `anchor_action` 上的**乘子** ∈ [0,1]，所以 floor 是 `final/start = 0.2`。

**没有加 L2-SP。** 冻结 Star 的 anchor 已经是一个 trust region，而且它约束的是真正要紧的量（预测的 velocity）而不是权重；再存一份 prefix 的 FP32 初值还要 17.9 GiB。

**没有加内部的 freeze-then-unfreeze 分段**（先只训残差、再放开 VLM）。这是明确的决定：一个 run 全开。

### 10.4 优化器：两个参数组，逐组裁剪

| | adapter | prefix |
| --- | --- | --- |
| 参数量 | 3,370,280 | 4,466,667,063 |
| peak LR | `1e-4` | `1e-5`（`prefix_lr_scale = 0.1`） |
| weight decay | `0.01` | **`0.0`**（decay-to-zero 对预训练骨干是错的先验） |
| 命名空间 | 无 | `prefix.` |

**梯度裁剪必须逐组做，不能用全局 norm。** 全局 norm 会被 4.47e9 个 prefix 参数完全主导，于是 adapter 那 3.3e6 个参数的有效 LR 被静默地按 prefix 的梯度大小缩放——这不是保守，是把 LR 交给了一个不相关的量。

### 10.5 必须读的 tripwire，不只是 loss

`s1_monitor.instruction_probe`：**只**把 VLM prefix 换成另一个 task 的指令重跑一遍，其他全部固定——同样的噪声、同样的 timestep，而且 Star 自己那条冻结 T5 context **仍然带着真的指令**。所以 delta 可以完全归因于 VLM payload 里的语言内容，不是已知的 `t5_empty` 敏感度（5.38× seed jitter）的重述。

`swapped_instruction_action_loss_delta` 必须明显为正。它一边向 0 衰减、而 `action_loss` 一边变好，就是 anchor 赢了、语言接地被丢掉了——这个失败在 `star_action_deviation_mean` 和 `paired_vlm_loss_deltas` 里都是**静默的**。任务数 < 2 时它报 `None` 而不是 `0.0`，所以"没测"永远不会读成"测了且塌了"。

### 10.6 B300 资源、snapshot 变成两个文件、以及预检

单节点 8 × B300（288 GiB HBM3e）。microbatch 1 的 per-rank 预算：

| 项 | GiB |
| --- | --- |
| forward/backward 峰值（实测，prefix 冻结时） | 71.4 |
| prefix 梯度 bf16 | 8.9 |
| FP32 master | 17.9 |
| FP32 master 梯度 | 17.9 |
| Adam m/v | 35.8 |
| **合计** | **≈152** |

`s1_train.py`（4 卡 A100 pilot 路径）**拒绝** `prefix_trainable`，走 `s1_elastic_train.py`。

其余前置条件：checkpoint 约 54 GB/个（不是 342 MB），所以 `checkpoint_every` 从 5 调到 25，磁盘峰值约 540 GB；host RAM ≥ 128 GB；wall-clock 按 world 8 × 128 样本/rank × 实测 ~2.0 s/样本 ≈ 256 s/update，600 updates ≈ **43 h**（上节点先跑一次 microbatch benchmark 再定；在 `checkpoint_every` 的任意整数倍处停都是合法的）。

**eval snapshot 变成两个文件。** v3 的 masters 不再只有 adapter：4.47e9 个参数在 `prefix.` 命名空间下。它们导出到 `prefix_finetuned.pt`（≈17.9 GiB），并在 provenance 里显式声明；`prefix_finetune_included` 与 config 的 `prefix_trainable` 互相交叉校验，prefix 文件里还存了 `adapter_model_sha256` 把两个文件绑在一起。于是"把一个 v3 adapter 配上**发布版** prefix 去评测"这种静默跑错另一个模型的情况在构造上不可能发生。

**还没做的预检**：`s1_elastic_train.py` 设了 `torch.use_deterministic_algorithms(True)`，而冻结的 prefix 从来没跑过 backward，某些 Qwen3-VL 的 backward kernel 可能没有确定性实现。上节点后**先跑一个 microbatch 的 forward+backward**再开 run。

**不要把 v3 铺到正在跑 v2 的节点上。** `CheckpointStore.set_base` 会把每一个 `s1_*.py` 的 hash 写进 run 的 immutable base，所以哪怕只是**新增**一个 `s1_*.py` 文件，都会让在跑的 v2 run 无法 resume。v3 要部署到独立目录。

### 10.7 代码改动

| 文件 | 改动 |
| --- | --- |
| `s1_port.py` | `resolve_segment_bounds` / `segment_count` / `normalized_layout` / `segment_residual` / `residual_parameters` / `v3_trainable_names`；`scheduled_gain` 增 `initial`；`anchor_action_scale`；v3 的 topology 与 on-disk format 常量 |
| `s1_logic.py` | 7 个新字段（`segment_rank` / `prefix_trainable` / `prefix_lr_scale` / `prefix_weight_decay` / `anchor_action_final` / `anchor_hold_updates` / `gate_initial` / `checkpoint_every`）+ 校验 + `anchor_action_for_update` / `prefix_lr_for_update`；全部 keyed out of `as_dict`，v2 的 provenance 字节不变 |
| `adapter.py` | `SegmentResidual`；`DepthAdapter` 在 `payload()` 里于 `projection` 之后、`img_emb` 之前插入残差；v3 的 `save`/`load`（含段布局比对） |
| `prefix.py` | `FrozenPrefix(trainable=...)`、`trainable_named()`、`PREFIX_TRAINABLE_PARAMETERS`（含四组直接挂在 flow module 上的 `*_align_embs` `nn.Parameter`）、`_unfreeze` 的 meta-tensor 保护 |
| `s1_optim.py` | `PREFIX_NAMESPACE`；两个参数组；**逐组** `clip_grad_norm_`；允许名单接受 `prefix.` 下的名字 |
| `s1_elastic_train.py` | prefix 进 optimizer；跨 update 的 visual cache 加 no-grad 校验；`trainable_digest` 钉住 4.47e9 的起点 |
| `s1_train.py` | 显式**拒绝** `prefix_trainable`（4 卡 A100 装不下），而不是半支持 |
| `s1_regraft.py` | `--target segment_residual_v3`：v2 的可训练集整体搬运，残差零初始化，报 `introduced_zero_init` |
| `s1_monitor.py` | `swapped_instructions` / `instruction_probe` 与 4 个 `swapped_instruction_*` 指标（第 10.5 节） |
| `s1_export_snapshot.py` | masters 按 `prefix.` 拆分；prefix 单独写 `prefix_finetuned.pt` 并绑定 adapter 文件的 sha256；provenance 增 `prefix_finetune_included` / `prefix_tensors` / `prefix_parameters` |
| `evaluation/{,c2r500_gt/}verify_snapshot.py` | v2/v3 合并分派，v3 的段数从张量**读出**再做自洽校验、参数总数**算出**而不是写死（该文件刻意不 import 任何 `s1_*`）；prefix 文件的格式/绑定/身份/有限性/计数校验；`committed` 的 master 比对按命名空间拆成两半；新增 `load_into_prefix` |
| `evaluation/{,c2r500_gt/}s1_eval_policy.py` | snapshot 带 prefix 时以 `trainable=True` 构造 `FrozenPrefix` 只为声明可加载集，加载后立刻钉回 `False` 走完全冻结的 `no_grad` 路径；v3 才传 `segment_rank`/`segment_layout`（其他 topology 传了会被 `DepthAdapter` 拒绝） |
| `s1_supervisor.py` | `require_pidfd()`：没有 pidfd 的解释器**拒绝**监管，而不是退化成 `os.kill`（见下） |

单测：`test_s1_port_v3.py`（41，新增）、`test_s1_port.py`、`test_s1_regraft.py`、`test_s1_elastic.py`、`test_s1_export_snapshot.py`（14，v3 的两文件导出 5 条新增）、`test_s1_monitor.py`（6，指令探针 2 条新增）、`test_stage_clean.py`，在 `AntiDataGen` 下 CPU **122 passed / 1 skipped**，无失败。

顺带修掉了第 8 节末尾记的那两个"本机环境既有失败"：

* `test_s1_monitor.py` 的假 dataset 早于 `swapped_instructions`，缺 `'instruction'` 键（真实的 `CleanWindows.records` 一直都有）。
* 本机 python 没有 `os.pidfd_open`（CPython 在编译期按 `HAVE_PIDFD_OPEN` 开关，针对旧 glibc 构建的 conda 包即使在 5.15 内核上也会缺）。`signal_owned` 原来会在**拆运行现场的时候**抛 `AttributeError`。不加 `os.kill` 回退：pidfd 的全部意义就是"在**已经持有 fd** 的情况下复查 ownership"，从而让信号不可能落到一个被回收的 PID 上，而共享节点上那个被回收的 PID 可能是别人的作业。所以改成启动时 `require_pidfd()` 硬拒绝，测试里对应 skip。

### 10.8 这一阶段仍然没做的事

* **`lambda_depth` 还是 0**，理由与第 9 节相同；v3 没有偷偷改这一项。
* **没有 name-sharded checkpointing**：54 GB 的 `state.pt` 整体写出，靠 `checkpoint_every = 25` 控制代价。
* **没有 L2-SP**（第 10.3 节）。
* **214 vs 286 token 的 payload 切分实验**仍在等门真的连上。
