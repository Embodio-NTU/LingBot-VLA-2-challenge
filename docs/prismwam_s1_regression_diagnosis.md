# PrismWAM-Star × LingBot VLM 融合 step900 能力退化诊断

2026-10-24。对象是 `feature/prismwam-lingbot-vlm` 上的 S1 方案（冻结 Star 主干/VAE/CLIP/T5/LingBot prefix，只训投影 P、40 个 gate 和 rank32 VLM k/v LoRA），训练 900 updates 后在 GT depth 评测下相对官方 PrismWAM-Star 基线出现全面退化。本文记录实测证据、两个独立根因和比赛规则约束下的修改方向。

本文所有数值都是本次实测，不是推断。诊断用的 RoboTwin 渲染观测（RGB+GT depth 配对帧）**仅用于离线度量 teacher depth 误差，没有、也不得进入任何训练流程**；训练数据仍只能是 clean release。

## 1. 退化幅度

step900 adapter（`adapter_sha256` c3f6e7a4…，run_id d8d441a417b242a4bb0680fcd5505d37），13 节点共 945 个有效回合：

| 配置 | S1 step900 | 官方 Star 基线 |
| --- | --- | --- |
| clean | 345/475 = 72.6% | 92.8% |
| randomized | 161/470 = 34.3% | 76.2% |

退化覆盖几乎全部 50 个任务。最差：open_microwave clean 10→0、handover_block clean 9→0、place_object_basket rand 10→1、blocks_ranking_rgb rand 8→0、scan_object rand 8→0。

clean 这一栏是**偏保守**的比较：S1 在 clean 上用 seen instruction（`launched-plan.json` 的 `instruction_split`），官方基线两栏都用 unseen。真实差距比表中更大。

## 2. 根因一：teacher depth 度量尺度未转换，训练/评测深度分布不同

用生产配方（MoGe-2 → LingBot-Depth MDM，`num_tokens=1200, resolution_level=3, apply_mask=False, enable_depth_mask=False`，权重 SHA256 与训练 recipe 一致）在 9 个任务 27 个视角上与 RoboTwin 对齐 GT depth 逐像素对照（同帧、同 K、同相机顺序）。

**单位和归一化公式没有问题。** 训练侧 `PrismWAMPort/s1_data.py:153` 与 GT 评测侧 `PrismWAMPort/evaluation/c2r500_gt/s1_eval_policy.py` 用的是同一个 `clamp(0,1.5)/1.5*2-1`；上游官方 `depth_min=0.0 / depth_max=1500.0`（毫米）与 S1 的米制 ×1.5 在数值上完全等价，含 `nan_to_num`、clip、[-1,1] 映射和 mosaic 几何。

**teacher 的相对几何很好，绝对尺度是错的，而且每个相机不同。**

| 量 | 实测 |
| --- | --- |
| Pearson r（teacher vs GT） | 0.846 – 0.993 |
| 原始 absrel 中位 | **1.221** |
| 单尺度对齐后 absrel 中位 | **0.0175** |
| head 相机拟合尺度 | 中位 0.904，范围 0.548 – 1.120 |
| wrist 相机拟合尺度 | 中位 0.333，范围 0.242 – 0.987 |

腕部深度被估成真值的 2–4 倍远。没有任何单一常数能修：head 需要 ≈1.0，wrist 需要 ≈3.0。

**最致命的后果是 1.5 m 截断。** teacher 在腕部视角有 3%–98% 的像素超过 1.5 m 被 clamp 到 +1，而 GT 在全部 27 个视角里超过 1.5 m 的像素是 **0.00%**。按 mosaic 像素权重（head 2/3、每 wrist 1/6）折算：

| task | mosaic VAE 空间 RMS | mosaic 远端饱和率 | GT 饱和率 |
| --- | --- | --- | --- |
| place_object_basket | 0.936 | 54.0% | 0.00% |
| open_microwave | 0.895 | 36.4% | 0.00% |
| click_bell | 0.762 | 31.5% | 0.00% |
| scan_object | 0.710 | 29.8% | 0.00% |
| blocks_ranking_rgb | 0.686 | 27.5% | 0.00% |
| beat_block_hammer | 0.598 | 16.4% | 0.00% |
| place_dual_shoes | 0.507 | 16.4% | 0.00% |
| handover_block | 0.535 | 3.3% | 0.00% |
| adjust_bottle (rand) | 0.387 | 3.2% | 0.00% |
| **均值** | **0.669** | **24.3%** | **0.00%** |

深度 VAE 输入张量值域只有 2.0，训练输入与评测输入的 RMS 差 0.669（约 1/3 值域），平均 24% 的像素在训练时被压成常数远平面，物体结构直接被截掉。**训练时喂给冻结 Star 的 depth 分布与评测时的 GT depth 分布不是同一个分布。**

叠加满权重的 depth flow loss：`PrismWAMPort/adapter.py:155` 的 `flow_loss` 直接 `sum(losses)`，depth 项（index 0）与 action 项（index 1）权重恒为 1.0，**没有任何配置开关可以调**。于是唯一可训的 adapter 被一个错误目标推着去改写 Star 原本在 GT depth 上学到的深度特征，方向对训练分布有效、对评测分布有害。

### 2.1 此前桌面标定失败是估计器病态，不是 teacher 不可修

| 参数化 | absrel 中位 | 参数稳定性 |
| --- | --- | --- |
| 不标定 | 1.221 | — |
| **1 参数：纯尺度** | **0.0175** | 良态 |
| 2 参数：scale + offset | 0.0161 | 崩：尺度 0.255–1.845，偏移 −0.835 ~ +0.239 m |

2 参数几乎没有精度收益却让参数完全不可辨识——在近平面、低深度方差的桌面小块上联合拟合 scale 和 offset 是病态的。这解释了 `evidence/s1_engineering_20261022/s1_manual_table_check.json` 里拟合尺度在 0.38–2.26 乱跳、24 视角只接受 4 个的现象，与 `S1.md:49` 记录的"calibration has not passed"。**改成每相机单尺度即可。**

## 3. 根因二：VLM 注入通路无界，`0.5·tanh(θ)` 是假边界

与深度无关的独立缺陷。在 step900 ckpt 上用真实 GT depth 观测做 A/B（同 seed，把 `theta` 置零即退回原版 Star 算术）：

adapter 在 40 个共享 block 的 depth cross-attention 内部写残差流（`adapter.py:55`，`out = out + (0.5*theta.tanh()) * extra`），action expert 看 depth token，所以 depth hidden state 一变 action 输入就变。训出来的门确实很小：`|0.5·tanh θ| ∈ [0.0091, 0.0335]`，中位 0.0221。

但上游 `prismwam/models/prismwam_star/dit.py`（本仓未 vendoring）的 `ImageTextCrossAttention` 中 `norm_k_img` **只归一化 k，不归一化 v**。优化器把 rank-32 LoRA 全压在无归一化的 v 路上：

| 量（40 层统计） | min | median | max |
| --- | --- | --- | --- |
| `‖vlm_v(x)‖ / ‖v_img(x)‖` | 22.2 | **108.6** | 225.7 |
| `‖vlm_k(x)‖ / ‖k_img(x)‖` | 1.11 | 1.46 | 1.97 |
| 未加门 `extra` / 原 `out` | 258 | 930 | 2695 |
| **加门后注入项 / 原 `out`** | **4.2** | **19.2** | **60.1** |

k 被 RMSNorm，放大没收益；v 无约束，于是 `0.5·tanh(θ)` 乘的是一个无界量。

动作后果：

| 对比（同一观测） | action chunk 差 RMS | 相对 | max |
| --- | --- | --- | --- |
| gated vs zero-gate（同 seed） | **0.168 rad** | 24.2% | 0.559 rad |
| 原版 Star 自身 seed 间抖动 | 0.014 rad | 2.1% | 0.051 rad |
| 融合模型自身 seed 间抖动 | 0.104 rad | 15.9% | 0.389 rad |

注入扰动是原版模型自噪声的 **12 倍**，且融合模型自身的 seed 敏感度涨了 7 倍。

## 4. 根因三、四：无锚点与 train-only dropout

- **无锚点**：没有对原版 Star 的 action 蒸馏/KL，没有对 gate/LoRA 的范数惩罚，checkpoint 选择也没有任何基于 GT depth 的 action 验证指标。"loss 在降"与"能力在掉"完全解耦。
- **train-only dropout**：clip_drop 0.5 / text_drop 0.2 / depth→RGB edge_drop 0.3 / style 0.5 / photo 1.0，300 updates 内 ramp 满，评测时全部关闭——又一层训练-评测分布差，且扰动的是冻结模块。

## 5. 已排除项（查过，不是原因）

| 项 | 结论 |
| --- | --- |
| 深度单位与归一化公式 | 官方 mm×1500 与 S1 m×1.5 数值完全等价（含 nan 处理、clip、[-1,1]、mosaic 几何） |
| attention mask 构造 | `adapter.py::predict_noise` 与原 `_predict_depth_action_noise` 的 all-ones rgb/depth self-mask 一致，无偏差 |
| `rand_device` | 上游 `infer_action` 默认且强制 `cpu`，无偏差 |
| `mot.train()` vs `eval()` | prismwam 源码内无任何 Dropout 模块，数值上无差别 |
| replan 节奏与历史更新 | replan 24、逐步观测，与官方一致 |

## 6. 比赛规则约束下的修改方向

规则限制训练数据只能用已有 clean release，不得使用与环境交互渲染的新数据。clean release 确认**没有 depth、没有点云**（`pointcloud` 为 `(140,0)` 空），所以深度必须靠估计，teacher 链路不能被真值替代。但**修正 teacher 尺度不需要真值、也不需要交互**。

### 6.1 release 内部自带的公制锚点（互相独立，可交叉校验）

clean release 每 episode 带 4 个相机（head / front / left / right）的逐帧 `intrinsic_cv` + `extrinsic_cv` + `cam2world_gl`。实测（adjust_bottle/episode0）：

- 基线：head–front 0.501 m、head–left 0.500 m、head–right 0.505 m、left–right 0.605 m
- 相机世界高度：head z=1.350、front z=0.850、wrist z≈1.006
- 腕部相机在部分 episode 有已知公制位移（该 episode left 相机移动 0.466 m）
- `front_camera` 不在评测的 3 相机内，是训练期白送的额外几何

公制尺度在 release 内部是**超定**的。可用锚点：

1. **跨视角一致性**：4 视角按候选尺度 `s_c` 反投影到世界，最小化重叠区域三维不一致；基线提供绝对单位。
2. **已知运动的腕部相机**：structure-from-known-motion 直接给出静态场景点的公制深度，正好修最差的腕部（实测尺度 0.24–0.33）。
3. **已知相机高度 + 官方桌面高度**：head z=1.350、桌面 0.74（`evidence/table_plane_provenance.json` 已有官方逐任务几何）→ 垂直距离硬约束。只拟合尺度，不拟合偏移（见 2.1）。
4. **机器人正运动学**：关节已知 + aloha-agilex URDF（评测 harness 的机器人描述，不是数据）→ 夹爪公制位置；腕部相机刚性安装且恒可见夹爪，是近距离强锚点。

**零真值验收门槛**：标定后 teacher 的 >1.5 m 饱和率应从实测 24.3% 降到 GT 的 0.00%，同时跨视角残差与桌面平面残差达标，三者同时过关才接受。现状是 `calibration_accepted: false` 直接进训练。

### 6.2 用冻结 Star 自己当尺度评分器（零几何推导的补充手段）

Star 的 depth MoT 原生就在 1.5 m / [-1,1] 约定里训过。把 teacher depth 乘候选尺度 `s_c` 喂进 `depth_condition`，取使 Star 自身 depth flow loss 最小的 `s_c`。只用 release 数据，直接优化真正要紧的量——匹配 Star 期望的输入分布，可与 6.1 的几何锚点互相验证。

**架构限制**：`adapter.py:115` 的 `condition_latents=depth_condition` 是必需输入，没有 RGB-only 的深度自举通路。Star 只能当评分器/先验，不能替代 teacher 当深度来源——"不用 teacher"在当前架构下走不通。

### 6.3 不依赖标定、可立刻执行的三项

1. **给注入通路加界**：v 路加与 k 对称的 RMSNorm，或对 `vlm_v` 单独加强 weight decay / 范数惩罚，或把 gate 挪到 LoRA 内侧使其无法被旁路放大。
2. **给 `flow_loss` 加模态权重，depth 权重降到 0**（或极低）：现在 `adapter.py:155` 是硬编码的 `sum(losses)`，需要先引入 `lambda_depth / lambda_action` 开关。teacher depth 不是真值就不该当监督目标，退化为纯条件输入。残余尺度误差的影响从"驱动唯一可训模块改写 Star 的深度特征"降级为"条件输入有噪声"。
3. **加锚点**：对原版 Star 的 action 输出做蒸馏/KL 正则；用 GT depth 下的 action 偏差做 early-stop 与 checkpoint 选择（原版 Star 自噪声 0.014 rad 是天然的尺度尺）。

> 2026-10-24 进展：实测尺度逐帧漂移，6.1 的每相机单尺度不够；改为逐视角桌面/墙面平面标定，已通过 GT 离线验证与 release 零真值核对并接入 S1 数据层，见 [prismwam_depth_scale_calibration.md](prismwam_depth_scale_calibration.md)。

> 2026-10-24 进展：6.3 三项已实现并通过 GPU 验证（`s1_config_fix_b8.json` 全开），见 [prismwam_s1_regression_fixes.md](prismwam_s1_regression_fixes.md)；尚未重训。

### 6.4 建议顺序

1. 先做 6.3 三项，重训确认能回到"至少不比原版 Star 差"。
2. 并行做每相机单尺度标定（6.1 锚点 + 6.2 评分器交叉验证），以饱和率→0% 为硬门槛。
3. 标定通过后把 depth 条件换成标定版，视情况恢复一个小的 `lambda_depth`。
4. 其余：去掉或大幅降低 train-only 的 clip/text/edge dropout，并在评测前做一次 dropout=0 的一致性检查；policy seed 对齐官方协议（官方基线是 seed 0）。

## 7. 证据与复现

| 文件 | 内容 |
| --- | --- |
| `PrismWAMPort/evidence/s1_regression_20261024/teacher_vs_gt.json` | 27 视角 teacher-vs-GT 完整度量；含权重 SHA256 与训练 recipe 一致性校验 |
| `PrismWAMPort/evidence/s1_regression_20261024/gate_injection_ab.json` | 40 层 gate/LoRA 幅度探针与 gated/zero-gate 动作分歧 |
| `PrismWAMPort/diagnose_teacher_vs_gt.py` | 第 2 节的测量脚本 |
| `PrismWAMPort/diagnose_gate_injection.py` | 第 3 节的测量脚本 |

两个诊断脚本都是只读的，不写入任何 checkpoint 或共享盘内容。GT depth 配对帧由评测运维侧的 `Operations/prismwam-step900-eval-20261023/run_robotwin_c2r.py --prepare-only`（在 `LingBotVLA` 运维仓，不在本仓）产生，**仅作离线误差度量，不进入训练**。

复现命令（teacher 侧需要 `lingbotvla` 环境，MoGe/MDM 导入依赖 `utils3d`/`timm`/`einops`；仿真 runtime 的 venv 缺这些包）：

```
python PrismWAMPort/diagnose_teacher_vs_gt.py \
  --vision <vision_models>  --moge <MoGe-2-vitb-normal/model.pt>  --mdm <lingbot-vla-v2-6b/depth/model.pt> \
  --obs <task>/initial_observation.npz ...  --out <outdir>
python PrismWAMPort/diagnose_gate_injection.py --root <eval bundle> --obs <initial_observation.npz> --out <report.json>
```
