# PrismWAM S1 step900 退化修正：注入界、模态权重与原版 Star 锚点

2026-10-24。实现 [step900 退化诊断](prismwam_s1_regression_diagnosis.md) 6.3 节中三项不依赖标定的修改。深度尺度问题另见 [逐视角尺度标定](prismwam_depth_scale_calibration.md)。三项都由 `S1Config` 显式开启；默认值与原 S1 目标完全一致，且不写入 `as_dict()`，旧 run 的 provenance、严格续训和评测 snapshot 的 config 校验均不受影响。启用全部三项的配置为 `PrismWAMPort/s1_config_fix_b8.json`（在 elastic B8 配置基础上增加 `lambda_depth=0`、`anchor_action=1`、`lora_bound=1`）。

## 1. VLM 注入通路加界（`lora_bound`）

根因：上游 `ImageTextCrossAttention` 只对 k 做 RMSNorm，v 无约束；step900 的 v-LoRA 长到冻结 `v_img` 的 108 倍（中位），`0.5·tanh(θ)` 的门乘的是无界量。

修改（`adapter.py::bounded`）：k、v 两路的 LoRA 增量逐 token 限制为 `‖Δ‖ ≤ lora_bound·‖冻结投影输出‖`。缩放因子在 no_grad 下计算：未超界时恰为 1（与原算术逐位一致），也不引入零范数处的梯度。门保持 `0.5·tanh(θ)`，theta=0 时仍逐位等于原版 Star。界是被训练函数的一部分：`DepthAdapter.save/load` 记录并校验 `lora_bound`，评测 `S1EvalPolicy` 从 snapshot 的训练 config 读取（旧 config 无此键，即不加界）。

## 2. `flow_loss` 模态权重（`lambda_depth` / `lambda_action`）

`flow_loss(..., weights=(λ_depth, λ_action))` 只对总损失加权，返回的分项仍是未加权值，便于日志对比。修正配置取 `lambda_depth=0`：teacher depth 不是真值，不再作为监督目标去改写 Star 的深度特征，只作为条件输入（标定后误差也已大幅降低）。depth token 仍参与前向，action 依旧能看到它。

## 3. 原版 Star 锚点（`anchor_depth` / `anchor_action`）

`S1Runtime.loss` 在开启锚点时，以同一组带噪输入和 timestep 下原版 Star 的速度预测为目标，再算一次 `flow_loss`（权重为 `anchor_depth`、`anchor_action`）。参考预测用 `predict_noise(..., vlm_payload=None)` 在 no_grad 下得到，即上游原始交叉注意力算术；不施加训练专用的 depth CLIP/text/edge dropout，所以参考就是部署形态的 Star。代价是每个 microbatch 多一次无梯度前向。分项顺序为 `[depth_flow, action_flow, depth_anchor, action_anchor]`。

checkpoint 选择：`s1_monitor.evaluate` 现在总是汇报每个验证窗口相对原版 Star 的偏离（`report_anchor=True`，即便锚点权重为 0），并给出部署形态（门开、CLIP 保留）的均值 `star_action_deviation_mean`，作为 early-stop / 选 checkpoint 的依据。

## 4. 验证

CPU：`test_s1 test_adapter test_s1_monitor test_s1_batched test_s1_batch_validation` 共 37 项通过。新增覆盖：界只在超限时生效、零门逐位等价、加界后梯度有限；`flow_loss` 权重；旧配置的 `as_dict` 不变、非法配置拒绝；runtime 损失组合（锚点参考去掉 dropout 参数、加权总和）；monitor 的偏离指标。

GPU（a7，A100 80GB；真实 Star、LingBot prefix 和 step900 adapter，未修改共享 bundle）：

**step900 adapter 加界前后**（`diagnose_lora_bound.py`，3 个 GT-depth 初始观测，同 seed）。把界施加在未加界训练出的权重上，只说明界能压住注入量，不等于加界训练的结果：

| 指标 | 不加界（step900 原样） | lora_bound=1.0 | lora_bound=0.5 |
| --- | --- | --- | --- |
| 注入项 / 原输出 RMS，中位 | 29.5 – 33.1 | 0.71 – 0.79 | 0.66 – 0.71 |
| 注入项 / 原输出 RMS，最大 | 61.7 – 82.2 | 1.52 – 1.66 | 1.27 – 1.44 |
| 开门后动作变化 / 原版 Star seed 噪声 | 1.66 – 3.02 | 0.23 – 0.49 | 0.21 – 0.39 |

**真实 S1Runtime 冒烟**（`smoke_star_anchor.py`，fix 配置，handover_block 渲染窗口，RGB 与 teacher depth，不读 GT）：

- 新初始化 adapter、无 dropout：锚点两项恰为 0.0，即与原版 Star 逐位一致；开启全部 dropout 时锚点为正（2.77 / 3.65），说明锚点约束的正是训练期扰动下的偏离。
- 一次真实反向：总损失 6.37384 = action 6.36955 + 1×action 锚点 0.00429，depth 项 0.800 未计入；projection/theta/vlm_k/vlm_v 梯度全部有限且非零；microbatch 1 峰值显存 71.4 GiB。
- step900 adapter 在同一窗口上相对原版 Star 的 action 偏离：不加界 0.090 – 0.441，加界 1.0 时 0.0004 – 0.0016。

未做：按 fix 配置的完整重训与 RoboTwin 评测。验收标准沿用诊断文档：重训后 GT-depth 评测至少不差于原版 Star（clean 92.8% / randomized 76.2%），并用 `star_action_deviation_mean` 选 checkpoint。`anchor_action=1`、`lora_bound=1` 是工程初值，需要由评测确定。train-only dropout 的下调（诊断 6.4 第 4 项）不在本次范围。

## 5. 证据

| 路径 | 内容 |
| --- | --- |
| `PrismWAMPort/evidence/s1_fixes_20261024/lora_bound_step900_probe.json` | 加界 A/B 完整输出 |
| `PrismWAMPort/evidence/s1_fixes_20261024/star_anchor_smoke.json` | 锚点、反向与 step900 偏离冒烟输出 |
| `PrismWAMPort/diagnose_lora_bound.py`、`PrismWAMPort/smoke_star_anchor.py` | 两个只读 GPU 脚本 |
