# 训练入口

本目录保留 baseline 到 10k 的实际训练链路和 V2b finetune。两者使用统一的 `train.py`，避免恢复逻辑分叉。

| 配置 | 恢复点 → 停止点 | 单卡 batch × 累积 |
| --- | --- | --- |
| `baseline_initial.yaml` | 官方基座 → 1000 | 4 × 32 |
| `baseline_resume1k.yaml` | 1000 → 9000 | 16 × 8 |
| `baseline_10k.yaml` | 9000 → 10000 | 16 × 8 |
| `finetune_v6.yaml` | 原始 baseline 8000 → 9500，完整 V6 | 16 × 8 |
| `finetune_v2b.yaml` | 原始 baseline 8000 → 16000 | 16 × 8 |
| `finetune_v2b_no_objects.yaml` | 原始 baseline 8000 → 12000 | 16 × 8 |
| `finetune_hard_p1.yaml` | V2b 9000 → 12000，35 个 P1 任务 | 16 × 8 |

均使用 8 GPU、global batch 1024、BF16、Muon、seed 42、compile；V6、无物体贴图和 P1 专项实验每 500 步保存，其余配置每 1000 步保存。**停止点与学习率周期分开：`scheduler_steps=50000` 始终保留历史 cosine 曲线。** 上表只是原训练阶段的可重启配置；不表示本次重新跑完了 10k/16k。

将 `paths.env.example` 复制到自己的 `paths.env`，填入计算节点上已有环境、官方基座、tokenizer、MoGe、clean 原始/处理后数据和干扰物库的绝对路径。路径可以位于任意挂载点；仓库不包含大体积数据或权重。环境基线：Python 3.12、PyTorch 2.8.0+cu128、CUDA toolkit 12.8；依赖列表见官方源码。启动不会安装或修改环境。若 torchcodec 缺 FFmpeg，显式设置 `RUNTIME_LIBS`。

```bash
export LINGBOT_PATHS_FILE=/absolute/path/to/paths.env
# 从官方基座开始；每次必须指定全新的运行目录。
bash Training/launch_baseline.sh --profile baseline_initial --run-dir /local/disk/baseline-0to1k

# 修改 paths.env 中 RESUME_CHECKPOINT 为上一阶段完整 checkpoint，再运行：
bash Training/launch_baseline.sh --profile baseline_resume1k --run-dir /local/disk/baseline-1kto9k
# 同理指定 9000 checkpoint：
bash Training/launch_baseline.sh --profile baseline_10k --run-dir /local/disk/baseline-9kto10k

# 指定原始 baseline 8000 checkpoint 和 clean 干扰物库：
bash Training/launch_finetune.sh --run-dir /local/disk/v2b-8kto16k

# 无物体贴图：不需要 DISTRACTOR_LIBRARY，8000→12000，每 500 步保存：
bash Training/launch.sh --profile finetune_v2b_no_objects --run-dir /local/disk/v2b-no-objects-8kto12k
```

运行目录内包含 `source/`（官方源码的可写副本及两个补丁）、`config.yaml`、`train_clean.txt`、`robot_configs/`、`data-view/`、`cache/`、`output/` 和 `provenance.json`。`data-view/` 只是显式数据路径的符号链接视图，用于保持已校验 episode 清单内容不变。checkpoint 在 `output/checkpoints/global_step_N/`，包含 model、optimizer 和每 rank 的 extra_state；不要只搬 model 子目录。

`prepare.py` 可独立生成运行目录而不启动训练：先 `set -a; source "$LINGBOT_PATHS_FILE"; set +a`，再用训练环境 Python 调用 `Training/prepare.py --profile ... --run-dir ...`。检查后启动须另选新目录；launcher 会拒绝已有目录。短程烟测可加 `--stop-step`；从烟测保存点恢复时加 `--resume-step`，同时修改 `RESUME_CHECKPOINT`，两者必须一致。正式运行用配置默认值。

恢复验证覆盖模型、优化器、scheduler、dataloader、步数和首批 batch；`checkpoint.patch` 禁止静默跳过优化器恢复。新 checkpoint 额外保存 Torch CPU/CUDA、Python、NumPy 随机状态。旧 checkpoint 仅有 Torch CPU 随机状态，恢复时明确记录此限制。仅加载可信训练 checkpoint。

V2b 保留 `NOT_FOR_SUBMISSION` 实验标记，算法和正式训练参数没有因本轮路径整理而更改。归一化统计未重新计算；`normalization_provenance.json` 中的旧列表哈希是历史来源，新的绝对路径列表哈希写入每次运行的 provenance。

`provenance.json` 记录结构提取时的原始文件及哈希，属于历史快照；路径重构后的版本以运行目录的文件哈希和 `../Results/smoke/` 验证记录为准。详细运维日志在 Git 忽略的 `../Operations/`。

无物体贴图配置同时关闭 `distractor.p` 与 `distractor.idle_focus_p`，移除素材库路径；保留原 V2b 的程序纹理 overlay、颜色/几何增强和指令替换。算法代码不变。此消融实验仍保留 `NOT_FOR_SUBMISSION`，移除 Copy-Paste 不等于剩余纹理 overlay 已获得比赛许可。

P1 专项训练使用 `--profile finetune_hard_p1 --task-list Training/data/train_hard_p1_20261020.txt`，任务来自用户指定 Excel「任务结论」中 P1 行去重，35 × 50 = 1750 条 clean episode。每 500 步保存，scheduler horizon 仍为 50000。恢复 V2b 9000 的模型、优化器、scheduler 和已保存 RNG，但任务集改变，显式重置 dataloader 到新数据流的 epoch 0 / step 0。`aug.sample_p=0.5` 是整个样本的增强门控，所有视角与当前/未来帧共享决定；未命中时不替换指令、不加状态噪声、不变换图像；命中时沿用 V2b 原有子项概率。默认 `sample_p=1` 保留历史行为。此配置保留 `NOT_FOR_SUBMISSION`。

## 正式 V6 增强续训

`finetune_v6` 使用原版完整 `regular_noise`（15 类程序图案，p0.3、alpha0.1–0.3），加颜色、几何、光度退化、Cutout 与 seen 指令替换；不含 line erasing 或 Copy-Paste。训练范围仍为 50×50 clean；从原 baseline 8000 完整 DCP 续训1500步，9500停止，每500步保存。学习率 horizon 仍50000。无需干扰物库。

```bash
export LINGBOT_PATHS_FILE=/absolute/path/to/paths.env
bash Training/launch.sh --profile finetune_v6 --run-dir /absolute/new-v6-8000-9500
```

prepare 按 `data.aug.profile` 安装 V6 模块，来源与哈希写入每次运行 provenance。方案选择的规则解释见 [V6 决策](../Competition/Rules/v6-augmentation-decision.md)，不等同主办方认证。

## 状态 / 视觉 token / 特征噪声

统一入口支持三项独立的模型内训练扰动：归一化关节高斯噪声与可学习空状态替换、保留 mRoPE 位置的可学习视觉 patch 掩码、按特征 RMS 缩放的视觉高斯噪声。视觉遮挡同步覆盖 DeepStack；推理 `.eval()` 全部关闭。

通过 `--input-perturbation Training/input_perturbation/default.yaml` 启用，示例参数为关节 std 0.03、状态丢弃 25%、patch 遮挡 10–30%、特征相对噪声 5–10%。首次从旧 DCP 启用新增向量时加 `--initialize-input-perturbation`；从新 checkpoint 重启时去掉该选项。已有配置默认关闭，详细参数、旧 checkpoint 迁移与验证范围见 [使用说明](input_perturbation/README.md)。

## V6之后的P1/P2高难专项（已准备，未启动）

配置为 [finetune_hard_p1p2_v6.yaml](configs/finetune_hard_p1p2_v6.yaml)，9500→11500，每500步保存。使用[48任务clean加权集合](data/hard_p1p2_v6/README.md)：P1/P2基础任务权重4:1，低优先级语义平衡，外层50%完全clean，另外50%中V6/A/B/C分别按70%/70%/70%/30%独立触发。prepare会安装共享门控和有状态加权采样器，并在9500首次切换时初始化新增可学习向量；首次切换重置数据流，本阶段中途恢复需加`--resume-dataloader`。完整路径、检查、启动与恢复命令见[接替说明](hard_tasks/HANDOFF.md)。
