# Embodio LingBot-VLA + PrismWAM-Star 复现与调优说明

团队：Embodio，team_id `1385359`。方案标识 `prism_fusion`；本轮评测checkpoint标识 `fusion_port_v3_step500`。默认采用本融合方案；PrismWAM-Star基础checkpoint来源为Hugging Face `THUSI-Lab/PrismWAM-Star`（`robotwin`，revision `4bee934a2e0c3b0244afadf0821e990e738d4c78`）。独立D16250是fallback，入口为 `bash eval.sh --variant lingbot_d16250`；融合的参赛适用性由赛方判断。

## 实现与配置

LingBot正式微调step10500的视觉语言prefix，经可训练投影接入公开PrismWAM-Star的深度image port；Star提供深度和动作模块。V2使用convex replacement，V3增加rank-8分段residual并微调LingBot prefix。Star基础模块保持冻结；V3训练张量包括721个prefix张量和46个adapter张量。推理不按任务切换模型。

训练链路以实际checkpoint来源为准：**V2训练至405，V3从该checkpoint参数初始化，再训练500步，V2/V3累计905步**。V3重新建立优化器、采样器和调度，不继承V2 optimizer state。各阶段cosine horizon均保留600、warmup50、global batch1024；V2/V3 seed分别20261024/20261026。原有V1投影warm-start是V2初始化依赖，不计入这905步，也不等于从随机投影开始训练。

动作flow loss权重1、depth flow loss权重0，冻结Star depth velocity anchor权重0.5；V2 action anchor为0.5，V3保持150步后按600步周期向0.1衰减。完整参数见 `02_代码材料/configs/prism_fusion/{v2,v3,stages}.json`。V2/V3指融合端口版本，与其他历史同名实验无关。

## 数据及处理

官方clean数据50任务×50条，共2500条；每任务45条训练、5条留出，2250/250互不交叉。训练动作来自clean release，随机化仅用于评测。RGB由固定版本官方解码器读取；冻结MoGe2→LingBot-Depth产生RGB估计深度，逐视图尺度处理采用相机矩阵及官方标准桌面/墙面几何常数；无仿真GT深度训练输入。原始深度和scale sidecar以源文件哈希关联，拟合缺失时用同相机最近有效尺度，不按教师输出筛选或加权episode。

推理明确使用**当前仿真GT深度**、当前RGB、[-16,-12,-8,-4,0]的RGB历史、相机内参、关节和指令。预测未来深度不意味着输入未来观测。每执行一个动作采集一次历史观测；H32、k24、flow10，单模型统一执行50个任务。模型Transformer使用BF16，scalar gates为FP32，冻结VAE/CLIP保持原生dtype；训练存储使用FP32 master。上述输入及公共Star权重的使用一并交赛方判断。

## 训练和复现步骤

从提交代码目录执行：

1. 按 `src/fusion/README.md` 创建独立融合环境，准备公开冻结权重、LingBot10500 prefix和clean数据；固定版本及哈希在 `assets/prism_fusion.manifest.json`、`assets/prism_fusion/`。
2. `prepare_runtime.py`在包外新目录组装本包源码和外部资产。`launch_depth.py`生成原始teacher深度；`finalize_data.py`完成校准、manifest与校验收据。
3. `bash train.sh v2`训练到405；V2初始投影资产须单独提供，或由历史V1完整run通过随包regraft脚本生成。
4. `bash train.sh v3`固定从V2 `checkpoint_00000405`初始化，训练500步。阶段内部的中断恢复使用`--resume`。
5. `bash eval.sh`启动单卡模型服务，依次运行50任务×两setting；参数、环境变量、路径和异常处理见代码README。融合默认target10，设置100并运行新输出目录才对应官方预算。

代码来自融合实现分支和本轮实际评测runtime快照；后者含加载/执行适配修正。确切revision及导入源码哈希见 `src/fusion/SOURCE_ORIGIN.json`，随包完整源码哈希见 `SOURCE_MANIFEST.sha256`。包内训练与评测入口不依赖开发branch的Operations目录或远端集群调度器。

## 结果与交付边界

本轮100个task/setting组合全部完成，各10个有效回合：clean462/500（92.4%）、randomized346/500（69.2%）、整体808/1000（80.8%），无待审查runtime error。逐任务官方字段JSON在 `01_评测结果/prism_fusion/results.json`，逐回合归档和校验脚本在 `evaluation_prism_fusion/`。

这是1000回合预算的完成记录，不是官方要求的10000回合全部完成。专家不可行与策略失败分开记录；成功和失败均纳入有效回合分母。

当前代码按实际评测格式加载“训练张量单文件+SINGLE_COMPLETE.json+外部冻结资产/prefix”。尚未提交最终整合的融合checkpoint或其VERIFIED.json，不能据代码材料认定权重文件已经齐备。整合后须核对加载格式与本轮已评测参数一致，再提供校验记录。本次完成源码、配置、结果和无GPU入口校验，未重跑905步训练或1000回合GPU评测。

## 评测环境披露

BlockElite云GPU平台，A100-SXM4-80GB，每模型服务1卡，本轮调度配置共38个GPU槽位。模型环境Python3.12.15、PyTorch2.10.0+cu128、Transformers4.57.3、FlashAttention2.8.3；CUDA12.8。仿真采用独立Python3.10环境和cuRobo0.7.8，原生RoboTwin动作执行与check_success。节点系统/驱动基线为Ubuntu22.04.4 LTS和NVIDIA570.158.01。依赖安装清单及构建方式见代码说明；没有单独维护本轮实测Dockerfile。
