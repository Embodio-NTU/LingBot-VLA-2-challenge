# 深度优先续训（PrismWAM 风格，16000 → 18000）

目标：在 LingBot VLA 2 上复现 PrismWAM（arXiv:2610.26564）在 RoboTwin clean→randomized（C2R）上的迁移能力。配置为 [depth_priority_16000.yaml](../configs/depth_priority_16000.yaml)，profile 名 `depth_priority_16000`。

## PrismWAM 结论与对应关系

PrismWAM 的动作 token 不直接读取 RGB，只读取观测深度与未来深度 token；损失为 `L_RGB + L_Depth + L_Action`，系数均为 1。RoboTwin-C2R 消融（clean / random）：

| 变体 | clean | random | 说明 |
| --- | --- | --- | --- |
| 完整模型 | 87.40 | 54.10 | |
| 去掉深度流 | 83.00 | 2.40 | 迁移几乎完全依赖深度 |
| 观测 RGB→动作直连 | 89.10 | 40.30 | clean 上升，random 明显下降 |
| 去掉 depth-only 预热 | 89.30 | 24.70 | |

机制：深度去掉颜色/纹理，只保留可迁移的几何。“RGB 直连”一行说明：动作直接看 RGB 能提高 clean，却会学到纹理捷径。

LingBot VLA 2 的结构不同：动作专家通过 attention 读取整个 VLM 前缀（RGB patch、语言、当前/未来深度 query、视频 query），深度只是蒸馏到 query 上的辅助目标。本 profile 用两项改动把模型推向 PrismWAM 的信息流，同时不改结构、不改推理：

1. **提高深度教师权重**：`depth_loss_weight` / `future_depth_loss_weight` 从 0.004 线性爬坡到 0.04。
2. **动作侧部分 RGB 切断**：训练时随机让 state/action 行看不到部分相机视角的 RGB patch，迫使动作经由深度 query 获取几何。

## 1. 深度权重

V7 实测原始 `depth_loss ≈ 0.32`、`future_depth_loss ≈ 0.39`、`vla_loss ≈ 0.013`。权重 0.004 时，每项加权深度损失约为动作损失的 10%；PrismWAM 的单位系数相当于再放大 25–30 倍。取 0.04：加权深度 ≈ 动作损失，即 PrismWAM 的“同等地位”，又避免一次性跳变。

16000–16500 按线性插值（每步增加相同权重）爬坡，之后恒定。模型内部仍乘基础权重 0.004；`train.py` 额外加上 `(w/0.004 − 1) × depth_loss`。因此日志中的 `Depth_Loss` 等仍是未加权原值，可与 V7 曲线直接对比；当前权重记录为 `align/depth_priority_depth_weight`、`align/depth_priority_future_depth_weight`，并写入 `training_metrics.jsonl`。

注意：当前深度教师只监督第一路相机（`camera_top`），腕部视角没有深度目标。

## 2. 部分遮挡：回答“完全遮掉视觉 token 是否偏移过大”

是的，完全遮掉会让动作专家的输入分布与 16000 checkpoint 及推理时差别过大。本 profile 不做全遮挡，而是**部分、只作用于动作侧、只在训练时生效**的切断：

- **只切 suffix 行**：仅 state/action 行对被选中 RGB patch 列的 attention 置零。语言、当前/未来深度 query、视频 query 仍完整看到 RGB，所以几何先被提取到深度 token，再传给动作（与 PrismWAM 的“动作读深度，不读 RGB”一致）。RGB token 本身不改，VLM 表征不受影响。
- **按视角切断**（`granularity: view`）：每路相机的 patch 是一段连续列，整段一起切断。也支持 `token`（逐 patch 随机）。
- **逐样本比例**：门控概率随深度权重同一时间表从 0 爬到 `sample_p = 0.5`；被选中的样本抽 `ratio ~ U[0.3, 0.7]`，每路相机以该概率被切断。稳态下约 57% 样本完全不切，约 7% 三路全切。
- **推理不变**：只在 `FlowMatchingV2.forward` 且 `self.training` 时生效，`predict_velocity` 保持完整 RGB；校验器要求 `sample_p < 1`，保证每个 batch 都有完整 RGB 样本，与推理条件一致。
- **静态图安全**：比例为 `[B]` 张量，切断是对 `att_2d_masks` 的矩形 AND，在构建 BlockMask 之前完成，形状不变，兼容 `torch.compile`。实际切断比例记录为 `align/action_rgb_cut_fraction`。

已有的另外两种“部分遮挡”继续沿用 V7 原值、未修改：`input_perturbation` B（可学习向量替换部分 patch，VLM 与动作都受影响）和未来视频 query 的逐样本阻断。新机制与它们正交。

随机数是 `(seed, step, rank, micro_index)` 的纯函数，严格恢复时可复现，无需额外 checkpoint 状态。

## 从 16000 恢复

除 `depth_priority`、`paired10500_arm: control`、步数（`max_steps: 18000`、`checkpoint_step_offset` / `expected_resume_step: 16000`）和任务权重路径外，配置与 V7 control 配方逐字节一致，因此可通过 `RESUME_INPUT_PERTURBATION_CONFIG_MISMATCH`、`RESUME_INPUT_MIXTURE_CONFIG_MISMATCH`、`PairedTraining.load()` 的 arm/policy 检查。余弦周期保持 `scheduler_steps: 50000`；停止步与学习率周期分离。任务权重 [task-weights.json](../data/depth_priority16000/task-weights.json) 与 V7 16000→18000 运行所用文件 SHA256 一致（`18fdb017…`）。

```bash
# paths.env 中 RESUME_CHECKPOINT 指向完整 16000 DCP（model/、optimizer/、.metadata、8 个 rank 的 extra_state/）
python Training/prepare.py --profile depth_priority_16000 --run-dir RUN_DIR
# 本阶段 checkpoint 重启（例如 17000）：
python Training/prepare.py --profile depth_priority_16000 --run-dir NEW_RUN_DIR --resume-dataloader --resume-step 17000
```

`prepare.py` 在 input perturbation 安装之后把切断实现安装到运行目录的源码副本，官方 `Competition/Code/` 不变。从本阶段 checkpoint 重启时，若 `depth_priority` 配置改动会报 `RESUME_DEPTH_PRIORITY_CONFIG_MISMATCH`；16000 checkpoint 尚无该字段，允许首次启用。若启用切断但源码未安装，启动即报 `DEPTH_PRIORITY_SOURCE_NOT_INSTALLED`。

远端部署时，`Training/depth_priority/` 必须与 `train.py` 同级复制，与 `input_perturbation/` 相同（V7 retry1 曾因缺少同级包失败）。

## 竞赛规则

- 只使用 50 任务 × 50 clean 轨迹；randomized 数据只用于测试。
- MoGe 深度教师是冻结的公开感知模型，仅作为辅助回归目标，与原 baseline 用法相同；只改变损失权重，不用于筛选或加权样本。提交时需披露。
- attention 切断不生成、替换或编辑任何场景内容，不属于禁止的背景替换、Copy-Paste、物体增删或生成式编辑。
- 单一权重集；推理路径不变。

## 建议的消融

在同一 16000 checkpoint、同一任务权重下各训到 18000，用 clean 与 randomized 评测比较：

1. V7 control（现有运行）：基线。
2. 只提高深度权重（`action_rgb_cut.enabled: false`）。
3. 本配置：深度权重 + 视角级切断。
4. 更强切断：`sample_p: 0.8` 或 `granularity: token`。

预期参照 PrismWAM：clean 可能略降，randomized 应上升。若 clean 降幅明显，先降低 `sample_p`，再考虑降低深度目标权重。

## 测试

```bash
PYTHONPATH="$PWD/Training:$PWD" python -m unittest Training.depth_priority.test_depth_priority
```

覆盖：配置校验、爬坡与损失补偿、切断比例的确定性与分布、切断只作用于 suffix 行且按视角整段、`torch.compile` 兼容、prepare 端到端安装与配方一致性、重启必须恢复数据流。GPU 前向尚未验证，首次运行前建议先跑短程冒烟（检查 `align/action_rgb_cut_fraction` 与权重曲线）。

当前 17000 → 19000 的 A/B 权重对照与独立诊断见 [DIAGNOSTICS.md](DIAGNOSTICS.md)。
