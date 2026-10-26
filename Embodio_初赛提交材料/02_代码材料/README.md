# Embodio 初赛代码材料

融合训练完整说明：[10500基础资产 → V2 → ORIGINAL V3 checkpoint500](../04_复现与调优说明/fusion500_training.md)。主方法仅包含 `v2`、`v3`；V2必须显式选择历史投影或随机初始化，来源记录独立保留。
## Embodio 微调实现与融合方案声明

本方案是 Embodio 的微调实现 **PrismLingBot**。V2 融合阶段将团队正式微调的 LingBot-VLA step-10500 视觉语言 prefix 与 `PrismWAM*` 集成，仅训练 adapter（投影及40层 gate offsets），共405步；此后统一称为 PrismLingBot。该策略集成显式未来深度预测与动作生成，深度及动作基础模块继承自 PrismWAM-Star。

考虑到 PrismWAM 本身是一个很强的基线，我们计划同时提交融合方案 checkpoint 和独立的 D 组 step-16250 checkpoint（`depth_d_16250`）。若赛方认为融合方案不符合比赛从 LingBot-VLA 出发进行微调的初衷或相关规则，请将本次提交视为仅提交独立的 step-16250 checkpoint，并以该版本配套的结果和复现材料进行评审；融合方案不参与成绩认定。最终是否接受融合方案，以赛方判定为准。

本包并列提供两个独立实现，由赛方选择采用哪一套模型及配套结果；不组合两个模型的成绩，也不按任务切换权重。**默认入口和顶层 `01_评测结果/results.json` 对应 PrismLingBot**。PrismWAM-Star 基础 checkpoint 来源为 Hugging Face 的 `THUSI-Lab/PrismWAM-Star`（`robotwin`，revision `4bee934a2e0c3b0244afadf0821e990e738d4c78`）；本团队融合训练后的参数及其来源另见融合说明。若赛方不接受融合方案，则使用独立 **D16250 fallback**，通过 `--variant lingbot_d16250` 显式选择。统一入口已包含两套实现，无需复制整套提交包。

| 实现 | 结果文件（相对提交根目录） | checkpoint 目录 | 复现说明 |
| --- | --- | --- | --- |
| 独立 LingBot D16250（fallback） | `01_评测结果/lingbot_d16250/results.json` | `03_模型权重/checkpoint/` | 本页及 `04_复现与调优说明/reproduction_report.md` |
| PrismLingBot（默认） | `01_评测结果/prism_fusion/results.json` | `03_模型权重/prism_fusion/checkpoint/` | [融合实现与入口](src/fusion/README.md) |

PrismLingBot 训练链路为 **V2 adapter 融合405步 → V3 继续训练500步，V2/V3 合计905步**。V3 从 V2 参数初始化，新增分段 residual 并训练视觉语言 prefix，重建优化器、采样器和学习率调度；两阶段各自保留600步的学习率周期。905 不包含更早的 LingBot step-10500 微调或其他初始化阶段。

V3 使用 clean demonstration 的动作 flow 主损失，并加入 **PrismLingBot 内部冻结策略参考分支的自蒸馏正则**，以限制已继承动作行为的偏移。参考分支使用模型内冻结的公开 Star 基座，绕过 adapter/prefix 注入，提供停止梯度的动作及深度 velocity 目标；它不经过 V2 融合后的 prefix→adapter 路径。该术语描述内部一致性约束，规则适用性仍由赛方判断。精确损失、分支定义及代码字段映射见[训练目标说明](src/fusion/README.md#训练目标与内部策略参考分支)。PrismLingBot 评测使用当前观测的仿真深度，输入和冻结/可训练模块均在融合说明披露。

融合结果为 clean 462/500（92.4%）、randomized 346/500（69.2%），总体 808/1000（80.8%）；50 个任务、两个 setting、每单元 10 回合。这是本次 1000 回合评测，不等同于官方每单元 100 回合的完整 10000 回合预算。D16250 的 10000 回合结果为 67.88%。

模型权重、原始/处理后数据、仿真安装和运行输出均不随 Git 提交。D16250 保留实际导出校验记录。融合权重整合及对应 `VERIFIED.json` 暂未提供，不能据当前代码包认定已交付可直接加载的融合权重。

## 默认融合入口与 fallback 选择

从本代码目录执行，环境和资产变量按 [融合说明](src/fusion/README.md) 设置：

```bash
# 默认融合方案；v2/v3分别使用说明中指定的新运行目录。
bash train.sh v2
bash train.sh v3
bash eval.sh

# 仅在采用D16250 fallback时，按下文配置D环境后执行。
bash eval.sh --variant lingbot_d16250
```

融合权重尚待整合时，默认入口会提示缺少必要资产，不会自动改用D16250。下列章节专门说明 **D16250 fallback**；默认融合的训练、环境和评测链路见上方融合说明。

## D 组 step-16250 fallback 训练链路

只使用 RoboTwin 2.0 Aloha-AgileX 的 50 个任务、每任务 50 个 clean episodes（共 2500 episodes）。训练阶段依次为：

1. `baseline_initial.yaml`：官方基座 → global step 1000，单卡 micro-batch 4、累积 32。
2. `baseline_resume1k.yaml`：1000 → 8000，单卡 micro-batch 16、累积 8。
3. `finetune_v6.yaml`：8000 → 9500，按规则边界实现的 V6 图像 overlay/退化增强，每 500 步保存。
4. `finetune_hard_p1p2_v6.yaml`：9500 → 10500，按固定 P1/P2 clean 任务/episode manifest 采样，并启用训练期 A/B/C 输入扰动。
5. `control_10500.yaml`：10500 → 13500，恢复 model、optimizer、scheduler 和各 rank RNG；由于任务采样权重改变，dataloader cursor 按配置有意重新开始，采样 manifest 固定且可核对。
6. `visual_control_16000.yaml`：13500 → 16000，沿用 control 配方并加入强视觉对照增强；每 500 步保存。
7. `depth_d_16250.yaml`：16000 → **16250**，从完整 16000 DCP 恢复，使用 D 组固定人工语义任务权重并重置 dataloader；沿用增强和输入扰动，每 250 步保存。当前/未来深度辅助损失由 0.004 向 0.03/0.04 线性爬坡，保留原定 500 步周期；不启用 action RGB cut。

全部训练数据来自上述 clean release；其中 9500→10500 阶段使用固定 48 任务子集（2400 episodes），其余阶段使用 50 个任务。各阶段有效任务集合与采样比例由对应 manifest 明确限定。

任务分档与采样权重结合 clean 演示自身统计量及人工对 release 中已有任务语义的分类，训练直接应用随包提供的固定配置。人工分档依据 clean `seen` 指令描述的操作内容，不要求由单一轨迹统计阈值推导。任务级优先级、任务内语义平衡和帧级歧义采样分别生效，具体数值、公式与实现入口见 [采样配置说明](configs/README.md)。

主干学习率沿用基座配方（1e-4、最低 5e-5、cosine horizon 50000），seed 42、BF16、Muon、8 GPU、global batch 1024。`teacher_uses_clean: true` 保证深度/DINO teacher 使用增广前图像；几何变换只对 teacher 同步应用以保持像素位置对齐，光照、噪声、模糊、压缩和遮挡不传给 teacher。

## D16250 环境安装与训练

训练/模型服务与仿真 worker 使用独立环境。固定依赖清单、FlashAttention wheel 校验、CUDA 扩展编译、Vulkan/FFmpeg 与官方仿真资产的完整步骤见 [环境构建](env/README.md)。训练前按 [模型及 clean 数据准备](assets/README.md) 下载、核验和转换 2500 clean episodes，并为 10500 之后的阶段生成 sidecar。所有命令仅依赖本提交目录和列明的外部资产，无需取得整个开发 branch。

```bash
cp src/Training/paths.env.example /path/to/private/paths.env
# 填入已有环境、基座/Tokenizer/MoGe、clean 数据和（续训时）完整 DCP 路径
export LINGBOT_PATHS_FILE=/path/to/private/paths.env

# 在已有环境中运行；每个阶段使用全新的 --run-dir。
bash train.sh --variant lingbot_d16250 --profile baseline_initial --run-dir /local/runs/embodio-0-1000
bash train.sh --variant lingbot_d16250 --profile baseline_resume1k --run-dir /local/runs/embodio-1000-8000
bash train.sh --variant lingbot_d16250 --profile finetune_v6 --run-dir /local/runs/embodio-v6-8000-9500
bash train.sh --variant lingbot_d16250 --profile finetune_hard_p1p2_v6 --run-dir /local/runs/embodio-hard-9500-10500
bash train.sh --variant lingbot_d16250 --profile control_10500 --run-dir /local/runs/embodio-control-10500-13500
bash train.sh --variant lingbot_d16250 --profile visual_control_16000 --run-dir /local/runs/embodio-visual-13500-16000
bash train.sh --variant lingbot_d16250 --profile depth_d_16250 --run-dir /local/runs/embodio-depth-d-16000-16250
```

把前一阶段的完整 DCP（包含 `model/`、`optimizer/`、`.metadata`、8 个 `extra_state`）填入 `RESUME_CHECKPOINT`；`paths.env.example` 中的 `HISTORY_SIDECARS` 仅供 10500 之后的 paired profile 使用。续训入口会严格核对 global step、scheduler horizon、optimizer、采样 contract 和随机状态，不会静默接受不完整 checkpoint。每次运行都会复制官方源码到独立 run directory、应用补丁、写出解析后的 `config.yaml` 和 `provenance.json`。

依赖基线为 Python 3.12、PyTorch 2.8.0+cu128、CUDA 12.8。启动脚本不安装或修改共享环境。

## D16250 fallback 评测入口

**评测环境披露：**实际结果在 BlockElite 平台以 CUDA + cuRobo 路径产生；系统为 Ubuntu 22.04.4 LTS，NVIDIA 驱动 570.158.01、CUDA 12.8、PyTorch 2.8.0+cu128。D 组本次评测使用 A100-SXM4-80GB × 13，数量按两个节点的分配 GPU 索引去重；每个模型服务使用单卡，fallback入口也使用单卡。基本环境信息与 Dockerfile 说明见 [评测环境披露](../04_复现与调优说明/evaluation_environment.md)。

D16250 fallback入口是 `eval.sh --variant lingbot_d16250 -> src/evaluation/run_official.py -> RTC/run_server.sh -> official_group.py`。它启动一个模型服务，并在仿真环境中依次运行 50 个任务的 clean/randomized 两个 setting。`official_worker.py` 是历史远端多 GPU worker 的兼容记录，不是当前提交入口；历史调度使用的外部 coordinator、node manifest 和远端路径不属于本提交包。

评测节点需准备模型/仿真两个环境、CUDA toolkit、Qwen tokenizer/config 和实际 step-16250 导出。`deployment/` 已包含经审阅的 wrapper、推理配置、robot config 和归一化统计。默认读取 `../03_模型权重/checkpoint/`；入口先校验 `VERIFIED.json`、step、1708 个 tensor 的 index 和分片大小/SHA256，再从包内源码自动组装模型 source，并在输出目录内复制 deployment、链接外部权重。不会向提交目录写运行数据。

```bash
export ROBOTWIN_INSTALL=/absolute/work/robotwin-install
export MODEL_ENV=/absolute/work/envs/model
export QWEN3VL_PATH=/absolute/models/Qwen3-VL-4B-Instruct-config
export CUDA_HOME=/absolute/cuda-12.8
export EVAL_OUTPUT=/absolute/eval/depth-d-16250
bash eval.sh --variant lingbot_d16250
```

可选覆盖项：`EVAL_CHECKPOINT_DIR` 指向实际导出，`EVAL_DEPLOYMENT` 指向兼容的部署副本，`EVAL_SOURCE` 指向已组装源码；通常不需设置后两项。`ROBOTWIN_ROOT` 默认且必须等于 `$ROBOTWIN_INSTALL/RoboTwin`。模型服务使用 `MODEL_ENV`，仿真 worker 使用 `$ROBOTWIN_INSTALL/env`；入口显式初始化 Python 路径、Vulkan、动态库和隔离缓存。评测固定 combined、k=35、H=50、flow steps=10、BF16、vision FlashAttention2、beta=10、alpha=1、d=0、policy seed=0。

正式运行前可用 `EPISODES_PER_CELL=1 bash eval.sh --variant lingbot_d16250 --tasks adjust_bottle --settings clean` 做真实闭环烟测；下一次必须使用新的 `EVAL_OUTPUT`。少量任务/回合只写 `summary.json`，仅 50 tasks × 两个 setting × 100 时生成官方格式 `results.json`。已有输出或端口占用会拒绝启动；失败保留日志及部分结果，正常/异常退出清理本次模型服务。此入口是单 GPU 顺序执行，不需要历史集群 coordinator。

## 从完整 DCP 导出推理权重

在模型环境执行，`EXPORT_SOURCE` 和 `EXPORT_DIR` 都使用新的包外目录。下例生成真实权重后才可将其放入官方 checkpoint 目录；当前工作副本有意不包含权重实体。

```bash
export EXPORT_SOURCE=/absolute/work/export-source
export EXPORT_DIR=/absolute/exports/depth_d_16250
"$MODEL_ENV/bin/python" -B src/evaluation/prepare_source.py --output "$EXPORT_SOURCE"
PYTHONPATH="$EXPORT_SOURCE" "$MODEL_ENV/bin/python" -B -m History.export \
  --checkpoint /absolute/runs/depth-d/output/checkpoints/global_step_16250 \
  --base-weights /absolute/models/lingbot-vla-v2-6b --output "$EXPORT_DIR"
"$MODEL_ENV/bin/python" -B src/evaluation/RTC/verify_checkpoint.py "$EXPORT_DIR"
```

导出读取可信完整 DCP：model/optimizer 各 128 个 `.distcp` 和各自 `.metadata`、8 个 rank extra_state，核对 global step/scheduler。训练专用 input embeddings 不进入推理导出；control 不得带 `history.pt`。导出逐张量核对官方 schema、有限值和读回等值，生成 safetensors、index、`SOURCE_STRUCTURE.json`、`VERIFIED.json`。CPU 导出需要容纳完整 6B state dict 的内存，不加载到 GPU。推理导出不能替代训练续训 checkpoint。

## 历史实现与当前入口

历史训练使用当时的阶段配置、run directory 中已应用的补丁及分布式启动入口；前两阶段保存的旧 checkpoint 只提供 Torch CPU RNG。当前训练入口额外记录 CUDA/Python/NumPy RNG 并严格检查恢复状态，但不能为旧 checkpoint 补出不存在的随机状态，故不承诺历史全过程逐位回放。停止点与 cosine horizon 50000 分离，1000→8000 使用原 baseline 在 8000 的保存点。

历史评测由外部 coordinator 生成每 GPU 的 `groups/<gpu>.json` 和 `config.json`，再执行 `official_worker.py --run <run> --gpu <id>`；该 worker 在各 GPU 启动一个常驻 combined server，按 task/setting、target、max_seed、skip_seeds 和 episode_offset 派发 `official_group.py`。旧 worker 依赖外部目录布置和节点环境，没有独立的源码/deployment 组装及完整汇总入口，保留它仅用于解释历史记录。D16250 fallback统一使用本页的 `eval.sh --variant lingbot_d16250` 完整链路，推理算法和单组任务执行协议沿用已记录实现。

本包没有修改 RoboTwin 任务的 `check_success()` 或任务定义；`official_group.py` 只负责官方环境的初始化、专家可行性筛选、策略调用和结果归档。LingBot 主干改动集中在 `src/Augmentation/`、`src/History/` 及对应 integration patches，训练配置中有明确引用。

D 组 16250 的 10000 个有效评测回合已归档，`../01_评测结果/lingbot_d16250/results.json` 已按官方模板填写（team_id `1385359`）。总成功率 67.88%，clean 83.54%，randomized 52.22%；详见 [评测归档](../04_复现与调优说明/evaluation16250/README.md)。

提交包当前不包含权重实体；`../03_模型权重/checkpoint/VERIFIED.json` 已提供实际 D 组 control step-16250 导出的校验记录（源路径已脱敏）。提交前按官方通道放入对应的 7 个 safetensors 分片和 index，并使用上述校验入口复核文件大小及 SHA-256。
