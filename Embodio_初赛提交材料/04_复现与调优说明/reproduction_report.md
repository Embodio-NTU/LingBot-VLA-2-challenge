# Embodio 双方案复现与调优说明

融合500完整训练方法、环境、来源与复现边界见 [fusion500_training.md](fusion500_training.md)；该文说明基于团队10500的V2融合、V3联合训练，并单独披露历史投影来源。
本包并列保留独立 LingBot D16250 与 PrismLingBot，供赛方选择。**默认入口与顶层results.json采用PrismLingBot**，其V2融合阶段集成团队LingBot10500与Hugging Face `THUSI-Lab/PrismWAM-Star`基础权重，仅训练adapter；此后统一称为PrismLingBot。V3以clean动作监督和内部冻结策略参考分支的自蒸馏正则继续训练，参考分支定义及规则适用边界见 [融合复现报告](prism_fusion_report.md)。本页“独立D16250 fallback”之后的详细章节专门说明备用方案；默认实现的结构、训练和入口见 [融合代码说明](../02_代码材料/src/fusion/README.md)。若融合方案未被赛方接受，则仅评审独立D16250及其配套材料。

| 方案 | 训练终点 | clean | randomized | 总体 |
| --- | --- | --- | --- | --- |
| 独立D16250 | LingBot global step16250 | 4177/5000（83.54%） | 2611/5000（52.22%） | 6788/10000（67.88%） |
| PrismLingBot | V2 adapter融合405步 → V3策略微调500步，共905 updates | 462/500（92.4%） | 346/500（69.2%） | 808/1000（80.8%） |

两个评测预算不同：D16250每任务/setting为100回合，融合为10回合。融合1000回合不能标记为官方10000回合预算已完成。融合权重整合和相应VERIFIED.json按交付安排另行补充。

## 独立D16250 fallback

## 基础信息

- 团队名称：Embodio（team_id `1385359`）
- 使用模型版本：`robbyant/lingbot-vla-v2-6b`，提交导出标签 `depth_d_16250`
- 代码版本：包内 `02_代码材料/SOURCE_MANIFEST.sha256` 固定源码与配置内容；上游 revision 见 `02_代码材料/env/README.md`
- 提交 checkpoint 名称：`depth_d_16250`（模型实体按提交通道另行放入）

## 复现边界

训练只读取 RoboTwin 2.0 Aloha-AgileX 的官方 clean demonstrations：50 tasks × 50 clean episodes = 2500 episodes。随机化评测场景只用于评测，不进入训练。请从官方发布的指定基座 `robbyant/lingbot-vla-v2-6b`、对应 tokenizer、MoGe/DINO teacher 和固定版本 clean 数据开始；上游源码和训练参数说明随 `02_代码材料/src/lingbot-vla-v2/` 提供，权重和数据在外部准备。

## 训练顺序

按 `02_代码材料/README.md` 的七个配置顺序运行。续训阶段必须从上一步的**完整 DCP**开始，且 `RESUME_CHECKPOINT` 的 global step 与配置一致：1000、8000、9500、10500、13500、16000。新增 `depth_d_16250.yaml` 从完整 16000 DCP 续训，`max_steps: 16250`、`save_steps: 250`；恢复 model/optimizer/scheduler/RNG，因任务权重调整而重置 dataloader。当前/未来深度辅助损失从 0.004 向 0.03/0.04 线性爬坡，保留原定 500 步周期，action RGB cut 关闭。

## clean 数据采样与权重来源

任务分档与采样权重结合官方 clean release 演示数据自身的统计量，以及人工对已有 `seen` 指令所描述任务语义的分类，在训练前固定为任务优先级配置。部分任务分档来自人工语义判断，因此分档不等同于某个轨迹统计量的统一阈值。P1、P2、normal 表示 clean 数据的训练采样优先级。重采样只改变原有 clean 样本的抽取频次，动作监督仍使用原演示标签；权重设定不使用评测轨迹、环境评分、randomized 数据、unseen 指令或教师输出。

| 阶段 | 固定任务分档与权重 | 配置文件（相对代码目录） |
| --- | --- | --- |
| 9500→10500 | 48 任务：35 个 P1、13 个 P2；基础权重 4:1，在层内平衡操作类别，任务内平衡 clean 指令的目标类别与颜色 | `src/Training/data/hard_p1p2_v6/manifest.json` |
| 10500→13500 | 50 任务：8 个 P1、36 个 P2、6 个 normal；基础权重 2.0、1.0、0.7，总权重 56.2 | `configs/task_weights_10500.json` |
| 13500→16000 | 沿用三层分档，对固定六个 clean 任务的基础权重乘 1.25，再归一化；总权重 58.7 | `configs/task_weights_16000.json` |
| 16000→16250（D） | 按 clean 任务语义人工调整固定任务权重，再归一化；总权重 66.39125 | `configs/task_weights_16250.json` |

13500→16000 阶段的六个任务是 `hanging_mug`、`move_can_pot`、`pick_diverse_bottles`、`put_bottles_dustbin`、`put_object_cabinet`、`turn_switch`。逐任务分档、最终权重和概率直接随包提供；复现读取这些固定配置，无需运行额外的任务分档生成程序。各阶段任务清单和采样公式见 [配置说明](../02_代码材料/configs/README.md)。

9500→10500 的语义平衡仅解析 clean `seen` 指令中已有的目标类别和颜色描述，匹配计数与指令哈希随 manifest 提供。10500 以后的帧级歧义标记由 clean 演示的 `joint_action/vector` 计算，包含关节反转、停顿与夹爪切换；`History/prepare_v2.py` 和 `History/ambiguity.py` 提供对应实现。任务先按固定权重抽样，再在指定任务内按歧义帧条件概率抽样，歧义帧全局占比受 30% 上限约束。帧级标记、任务级分档与 13500→16000 阶段的六任务乘数是三个独立配置层。

提交 control 模型的输入扰动只在训练模式启用，推理 `.eval()` 不启用；该提交不包含历史注入分支。

## V6 与强视觉增强

V6 保留 regular noise 的浅色 procedural overlay，并叠加颜色/几何/光度退化、遮挡和已存在的指令替换；不做背景纹理替换、物体 Copy-Paste/CutMix、物体插入/删除/替换或 segmentation 合成。几何增强同步作用于 teacher，非几何增强只作用于 policy 输入。13500→16000 及 D 组续训配置在 10% global clean 桶之外使用强视觉对照参数：色彩/色温、轻微缩放平移、避开启发式保护区的矩形遮挡、噪声、互斥模糊；保护区是图像退化的安全启发式，不依赖仿真 segmentation。这里的“规则边界”是实现约束说明，不代表主办方对该实现作出额外认证。

## 输入扰动和历史注入

9500→10500 配置中的 A/B/C 分别是归一化关节噪声和可学习空状态、保持 mRoPE/DeepStack 长度不变的视觉 patch mask、按特征 RMS 的相对高斯噪声。三类 gate 由同一 clean/augmentation 分支产生，互相独立。10500 后的 control 分支只保留与 paired sampler 对齐所需的 clean sidecar 读取和随机流；不启用历史 FK residual、历史编码器或独立历史 AdamW。历史注入仅属于对照实验分支，16250 提交模型和评测均为 control。

## 评测

官方评测应覆盖 50 tasks × {clean, randomized} × 100 valid episodes = 10000 episodes，并保留每任务分母、成功数、invalid_env/runtime_error、checkpoint、seed、场景版本和推理版本。D16250入口为 `bash 02_代码材料/eval.sh --variant lingbot_d16250`，它调用包内 `src/evaluation/run_official.py`，由 `RTC/sim_env.sh` 初始化仿真 worker；历史远端多 GPU 调度器只作为历史实现记录，不是提交入口。评测 adapter 固定 combined、H=50、flow=10、k=35，服务器会核对模型和部署元数据。

clean 单 setting 命令为 `bash eval.sh --variant lingbot_d16250 --settings clean`，randomized 为 `bash eval.sh --variant lingbot_d16250 --settings randomized`（从代码目录执行并分别使用新的 `EVAL_OUTPUT`）；D16250完整结果使用 `bash eval.sh --variant lingbot_d16250` 一次运行两个 setting。模型和仿真环境、RoboTwin revision 及所有外部资源见代码目录的 `env/README.md` 和 `assets/README.md`。

**评测环境：**BlockElite 云 GPU 平台，Ubuntu 22.04.4 LTS，NVIDIA 驱动 570.158.01，CUDA 12.8、PyTorch 2.8.0+cu128；模型/仿真 Python 分别为 3.12.15/3.10.22，运动规划器为 cuRobo 0.7.8。D 组本次评测在两个节点共分配 13 个 A100-SXM4-80GB GPU 槽位；单模型服务使用 1 卡。基本环境信息与 Dockerfile 说明见 [评测环境披露](evaluation_environment.md)。

## 运行记录

每次训练 run directory 会写解析配置、数据列表哈希、源码哈希和 checkpoint provenance。数据、sidecar、仿真缓存和运行输出均在包外；当前 checkpoint 目录只提供实际导出对应的 `VERIFIED.json`，正式提交时需放入与评测结果对应的真实导出。`01_评测结果/lingbot_d16250/results.json` 已按官方 JSON 模板填写，team_id 为 `1385359`。

## D 组 16250 最终评测记录

50 个任务 × clean/randomized × 每单元 100 个有效回合已收齐，6788/10000（67.88%）；clean 4177/5000（83.54%），randomized 2611/5000（52.22%）。无效环境和运行错误不计入有效策略回合分母；逐任务结果、逐回合 ledger 明细、评测配置和权重核验收据见 [评测归档](evaluation16250/README.md)。

## 一键复现入口

- 训练：`bash 02_代码材料/train.sh --variant lingbot_d16250`，按 `02_代码材料/README.md` 中的七个 profile 顺序执行。
- 评测：`bash 02_代码材料/eval.sh --variant lingbot_d16250`，加载 `03_模型权重/checkpoint/` 的真实导出并映射为 `depth_d_16250`，分别运行 clean 和 randomized。
- 训练配置：`02_代码材料/configs/`；robot config：官方 RoboTwin 安装中的 `assets/embodiments/aloha-agilex/config.yml`，以及 deployment 中的 `configs/robot_configs/robotwin.yaml`。
- 依赖安装与完整构建：见 `02_代码材料/env/README.md` 和分开的 model/sim 固定安装列表；clean 数据转换及 sidecar 生成见 `02_代码材料/assets/README.md`；DCP 导出命令见代码 README。

## 代码改动说明

- LingBot-VLA 2.0：使用 `src/Augmentation/integration.patch`、`src/Training/checkpoint.patch`、`src/History/integration.patch` 及 `src/History/` 的 paired control 适配；训练配置和 README 对输入增强、采样和历史分支有说明。
- RoboTwin 官方评测代码：不修改任务定义和 `check_success()`。本包新增的 `src/evaluation/official_group.py` 只负责调用官方环境并记录结果；`run_official.py` 和 `RTC/` 是模型服务与动作协议适配器。
- 调度入口：提交使用 `run_official.py` 的单机完整链路；历史远端多 GPU worker 仅保留在 `official_worker.py` 作为实现记录，不作为提交命令。

## 调优说明

- 训练参数：seed 42、BF16、Muon、8 GPU、global batch 1024、cosine horizon 50000，停止步数 16250。
- 数据处理：仅使用官方 Aloha-AgileX clean demonstrations；随机化数据只用于评测。任务级采样优先级依据 clean 演示自身统计量与人工对已有 `seen` 指令任务语义的分类离线固定，训练期间不调用环境。
- 模型结构：保留 LingBot-VLA 2.0 主干，训练期使用 V6 像素退化和 paired control 采样适配；D 阶段提高冻结 MoGe 教师的深度辅助损失权重，不增加推理模块。
- 推理策略：单一 `depth_d_16250` 权重，combined、H=50、flow steps=10、k=35，并进行归一化空间动作 crossfade。
- 主要改进方向：通过 clean 任务优先级采样、指令语义平衡与轨迹歧义帧采样分配训练预算，通过像素/状态/特征扰动提升鲁棒性，通过固定动作块执行和 crossfade 改善动作连续性；最终整体成功率为 67.88%。本报告不将这些单项的独立因果增益写成未经配对消融验证的数值。
