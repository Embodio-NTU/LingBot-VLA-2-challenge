# 训练入口

本目录保留 baseline 到 10k 的实际训练链路和 V2b finetune。两者使用统一的 `train.py`，避免恢复逻辑分叉。

| 配置 | 恢复点 → 停止点 | 单卡 batch × 累积 |
| --- | --- | --- |
| `baseline_initial.yaml` | 官方基座 → 1000 | 4 × 32 |
| `baseline_resume1k.yaml` | 1000 → 9000 | 16 × 8 |
| `baseline_10k.yaml` | 9000 → 10000 | 16 × 8 |
| `finetune_v2b.yaml` | 原始 baseline 8000 → 16000 | 16 × 8 |
| `finetune_v4_occlusion.yaml` | 原始 baseline 8000 → 16000（照搬 V2b，⚠️ 待确认） | 16 × 8 |
| `finetune_v4b_global_texture.yaml` | 同 V4（⚠️ 待确认，**不得提交**：全局纹理叠加可能触碰 §2.1.2） | 16 × 8 |

均使用 8 GPU、global batch 1024、BF16、Muon、seed 42、compile，每 1000 步保存。**停止点与学习率周期分开：`scheduler_steps=50000` 始终保留历史 cosine 曲线。** 上表只是原训练阶段的可重启配置；不表示本次重新跑完了 10k/16k。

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
# V4 遮挡块：同样从原始 8000 checkpoint 恢复，不需要干扰物库（尚未训练，偏置放置待主办方确认）：
bash Training/launch.sh --profile finetune_v4_occlusion --run-dir /local/disk/v4-8kto16k
# V4b = V4 + 全局纹理叠加：在主办方书面确认前不得提交（尚未训练）：
bash Training/launch.sh --profile finetune_v4b_global_texture --run-dir /local/disk/v4b-8kto16k
```

V4 运行目录会带上 `PENDING_ORGANIZER_CONFIRMATION` 标记，说明见 [Augmentation/README.md](../Augmentation/README.md#v4-遮挡块cutout--random-erasing)。V4b 运行目录另带 `NOT_FOR_SUBMISSION` 标记，说明见 [V4b 一节](../Augmentation/README.md#v4b-全局纹理叠加待主办方确认不得提交)。

运行目录内包含 `source/`（官方源码的可写副本及两个补丁）、`config.yaml`、`train_clean.txt`、`robot_configs/`、`data-view/`、`cache/`、`output/` 和 `provenance.json`。`data-view/` 只是显式数据路径的符号链接视图，用于保持已校验 episode 清单内容不变。checkpoint 在 `output/checkpoints/global_step_N/`，包含 model、optimizer 和每 rank 的 extra_state；不要只搬 model 子目录。

`prepare.py` 可独立生成运行目录而不启动训练：先 `set -a; source "$LINGBOT_PATHS_FILE"; set +a`，再用训练环境 Python 调用 `Training/prepare.py --profile ... --run-dir ...`。检查后启动须另选新目录；launcher 会拒绝已有目录。短程烟测可加 `--stop-step`；从烟测保存点恢复时加 `--resume-step`，同时修改 `RESUME_CHECKPOINT`，两者必须一致。正式运行用配置默认值。

恢复验证覆盖模型、优化器、scheduler、dataloader、步数和首批 batch；`checkpoint.patch` 禁止静默跳过优化器恢复。新 checkpoint 额外保存 Torch CPU/CUDA、Python、NumPy 随机状态。旧 checkpoint 仅有 Torch CPU 随机状态，恢复时明确记录此限制。仅加载可信训练 checkpoint。

V2b 保留 `NOT_FOR_SUBMISSION` 实验标记，算法和正式训练参数没有因本轮路径整理而更改。归一化统计未重新计算；`normalization_provenance.json` 中的旧列表哈希是历史来源，新的绝对路径列表哈希写入每次运行的 provenance。

`provenance.json` 记录结构提取时的原始文件及哈希，属于历史快照；路径重构后的版本以运行目录的文件哈希和 `../Results/smoke/` 验证记录为准。详细运维日志在 Git 忽略的 `../Operations/`。
