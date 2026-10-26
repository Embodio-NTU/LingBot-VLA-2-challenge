# Embodio 初赛代码材料

本目录保存 Embodio 正式提交模型（16000 步）的可复现训练入口、配置和评测适配器。模型权重、RoboTwin 原始/处理后数据、历史 sidecar、仿真安装和运行输出均不随 Git 提交；通过本地 `paths.env` 或评测节点配置文件接入。

## 正式训练链路

只使用 RoboTwin 2.0 Aloha-AgileX 的 50 个任务、每任务 50 个 clean episodes（共 2500 episodes）。训练阶段依次为：

1. `baseline_initial.yaml`：官方基座 → global step 1000，单卡 micro-batch 4、累积 32。
2. `baseline_resume1k.yaml`：1000 → 8000，单卡 micro-batch 16、累积 8。
3. `finetune_v6.yaml`：8000 → 9500，按规则边界实现的 V6 图像 overlay/退化增强，每 500 步保存。
4. `finetune_hard_p1p2_v6.yaml`：9500 → 10500，按固定 P1/P2 clean 任务/episode manifest 采样，并启用训练期 A/B/C 输入扰动。
5. `control_10500.yaml`：10500 → 13500，完整优化器、scheduler、dataloader 和 RNG 恢复；任务权重和歧义帧采样来自 `task_weights_10500.json`。
6. `visual_control_16000.yaml`：13500 → **16000**，沿用 control 配方并加入强视觉对照增强；每 500 步保存。16000 是本提交选择的停止点。

主干学习率沿用基座配方（1e-4、最低 5e-5、cosine horizon 50000），seed 42、BF16、Muon、8 GPU、global batch 1024。`teacher_uses_clean: true` 保证深度/DINO teacher 使用增广前图像；几何变换只对 teacher 同步应用以保持像素位置对齐，光照、噪声、模糊、压缩和遮挡不传给 teacher。

## 环境与训练

```bash
cp src/Training/paths.env.example /path/to/private/paths.env
# 填入已有环境、基座/Tokenizer/MoGe、clean 数据和（续训时）完整 DCP 路径
export LINGBOT_PATHS_FILE=/path/to/private/paths.env

# 在已有环境中运行；每个阶段使用全新的 --run-dir。
bash train.sh --profile baseline_initial --run-dir /local/runs/embodio-0-1000
bash train.sh --profile baseline_resume1k --run-dir /local/runs/embodio-1000-8000
bash train.sh --profile finetune_v6 --run-dir /local/runs/embodio-v6-8000-9500
bash train.sh --profile finetune_hard_p1p2_v6 --run-dir /local/runs/embodio-hard-9500-10500
bash train.sh --profile control_10500 --run-dir /local/runs/embodio-control-10500-13500
bash train.sh --profile visual_control_16000 --run-dir /local/runs/embodio-visual-13500-16000
```

把前一阶段的完整 DCP（包含 `model/`、`optimizer/`、`.metadata`、8 个 `extra_state`）填入 `RESUME_CHECKPOINT`；`paths.env.example` 中的 `HISTORY_SIDECARS` 仅供 10500 之后的 paired profile 使用。续训入口会严格核对 global step、scheduler horizon、optimizer、采样 contract 和随机状态，不会静默接受不完整 checkpoint。每次运行都会复制官方源码到独立 run directory、应用补丁、写出解析后的 `config.yaml` 和 `provenance.json`。

依赖基线为 Python 3.12、PyTorch 2.8.0+cu128、CUDA 12.8。启动脚本不安装或修改共享环境。

## 评测

`eval.sh` 使用 `src/evaluation/run_official.py` 启动已审阅的 combined k=35 评测 adapter，并顺序运行 50 个任务的 clean/randomized 两个 setting。评测节点必须在仓库外准备 RoboTwin 安装、模型部署目录、推理环境和 `paired_control_16000` 模型导出。示例：

```bash
export ROBOTWIN_ROOT=/private/RoboTwin
export ROBOTWIN_INSTALL=/private/robotwin-install
export EVAL_DEPLOYMENT=/private/deployment
export EVAL_SOURCE=/private/lingbot-vla-v2
export MODEL_ENV=/private/envs/lingbotvla
export QWEN3VL_PATH=/private/models/Qwen3-VL-4B-Instruct-config
export CUDA_HOME=/usr/local/cuda
export EVAL_OUTPUT=/private/eval/paired-control-16000
bash eval.sh
```

16000 的 10000 个有效评测回合已归档，`../01_评测结果/results.json` 已按提供的官方模板填写（team_id `1385359`）。总成功率 68.25%，clean 88.14%，randomized 48.36%。回合由每任务/设置此前 10 回合与新增 90 回合组成；详见 [评测归档与口径](../04_复现与调优说明/evaluation16000/README.md)。

提交时不上传 checkpoint；`../03_模型权重/checkpoint/` 只保留占位文件。
