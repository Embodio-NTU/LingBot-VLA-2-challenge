# Embodio · LingBot VLA 2 Challenge

本仓库是 Embodio 团队的参赛训练仓库，维护官方资源索引、clean-only baseline 微调、增强实现与实验结果。本文件只保存每个 session 都需要的约定；逐次操作、状态与证据写入 `Operations/`，结果归档到 `Results/`，不要在此追加流水账。

## 比赛边界

- 实现、训练、增强与提交方案必须以比赛规则为边界。开始相关开发前阅读 [规则入口](Competition/Rules/README.md)、[仿真规则](Competition/Rules/simulation-rules.md)；完整背景见 [赛题说明](Competition/Rules/competition-guide.md)，提交要求见 [submission.md](Competition/Rules/submission.md)。有歧义时查官方最新说明或取得澄清，不用内部实验授权代替比赛许可。
- 指定基座为 `robbyant/lingbot-vla-v2-6b`；训练只用 RoboTwin 2.0 Aloha-AgileX **50 tasks × 50 clean episodes = 2500**。禁止 randomized 数据参与训练。基座与数据来源、固定版本及哈希见 `Competition/Baseline/`、`Competition/Data/`。
- 官方评测要求 50 tasks × clean/randomized × 每任务100次，共10000次。历史每任务10回合、专家可行性预筛和配对 seed 的探索评测不能直接视为官方提交结果。
- 规则摘要明确禁止背景纹理替换、物体 Copy-Paste/CutMix、插入/删除/替换物体等场景内容合成。现有 V2/V3/V2b 属于历史探索实验，不能认定参赛合规；保留 `NOT_FOR_SUBMISSION`，V3 标明 ORACLE。新增参赛实现须遵守允许的增强范围。

## 仓库资产

| 路径 | 内容与使用方式 |
| --- | --- |
| `Competition/` | 官方规则、基座/clean 数据索引、评测资源说明及固定版本官方源码；`Code/lingbot-vla-v2/` 保留上游原样 |
| `Training/` | 统一 `train.py`、启动/环境脚本、`prepare.py`、checkpoint 补丁和四个阶段配置；用法见 [训练说明](Training/README.md) |
| `Training/data/` | 50任务清单、2500 episode 元信息、clean 归一化统计；不包含实体训练数据 |
| `Augmentation/` | 当前 V2b 算法、六文件接入补丁、clean 干扰物构建器及26项回归测试 |
| `Results/` | 评测、精度对照、k消融、增强与诊断结果；完成范围以 [结果索引](Results/README.md) 和各报告为准 |
| `Operations/` | Git 忽略的远端部署记录、监控、完整日志、旧代码与文档快照；不是新的开发入口 |

旧 `references/` 已归档到 `Operations/_archive/references-20261020/`，当前脚本不得依赖它。旧版 AGENTS 全文在 `Operations/_archive/agents-history/`。权重、原始/处理后数据、checkpoint、视频与运行输出不提交 Git。

## 开发与运行约定

- 本项目工作区明确位于 **RBS-PC**：`/home/CNS2026401561/Projects/LingBotVLA`，hostname `CNS202640156102`；这是本项目对一般 ROG 工作副本约定的覆盖。`ROG-Ubuntu` 的 hostname 为 `CNS202640156187`，两者不可混淆。
- GPU 重训练/仿真在 BlockElite；联网前检查网络/VPN/DNS 与 `~/.ssh/config` 及其 Include，连接使用别名并以 `ssh -G <alias>` 为准。远端核验 hostname、账号、资源占用，不能凭历史记录判断空闲或存活。ROG Windows/Ubuntu 是同一台双启动机器。
- 通过 `LINGBOT_PATHS_FILE` 指向本机路径配置，模板为 `Training/paths.env.example`。`prepare.py` 在**全新运行目录**复制官方源码并应用团队补丁；机器绝对路径留在本地配置，禁止重新写入通用脚本。
- baseline 三阶段为 0→1000（mbs4/accum32）、1000→9000、9000→10000（后两者mbs16/accum8）；V2b 为原始8000→16000。均8GPU、global batch1024、BF16、Muon、compile、seed42。**停止步数与学习率周期分离，历史 cosine horizon 保持50000。** 不把停止点改成学习率周期。
- 完整续训须恢复 model、optimizer、scheduler、dataloader 与已保存的 RNG，严格验证步数、LR及首批 batch。DCP 必须保留 `model/`、`optimizer/`、`.metadata` 与8个rank的 `extra_state/`，不能只拿模型子目录冒充完整恢复。旧 checkpoint 只存 Torch CPU RNG；新入口另外保存 CUDA/Python/NumPy RNG。
- 环境基线 Python3.12 / PyTorch2.8.0+cu128 / CUDA12.8；复用已有独立环境，不擅自更新共享 Conda。路径重构已通过26项CPU回归和五段8×A100训练/保存/恢复烟测，见 [烟测报告](Results/smoke/path-refactor-20261020/README.md)；这不是完整训练或策略评测。

## 远端资源与 clean 数据

以下是已记录的资源位置，不表示当前在线或目录在所有节点均可见。`R = /media/home/chenyuhong/lingbot`，通常使用 `chenyuhong` 账号。

| 资源 | 已知位置 |
| --- | --- |
| clean 原始数据 | `R/data/clean_raw/extracted`（`RAW_DATA`） |
| clean LeRobot 数据 | `R/data/clean_processed/lerobot`（`PROCESSED_DATA`）；历史统计549787帧 |
| 官方初始权重 | `R/models/lingbot-vla-v2-6b` |
| tokenizer / MoGe | `R/models/Qwen3-VL-4B-Instruct-config` / `R/models/MoGe-2-vitb-normal/model.pt` |
| 原训练环境 / CUDA工具链 | `R/envs/lingbotvla` / `R/envs/cuda128-build` |
| 500个clean干扰物 | `/mnt/cyh/lingbot_aug_resume8000_20261018/assets/distractors`；仅用于历史增强实验 |

| Remote | 角色与已知工作区 |
| --- | --- |
| `a4` / lyg2108 | 原baseline训练；旧部署 `R/repos/lingbot-vla-v2`、`R/source`；后续输出迁至下表 `/mnt/cyh` |
| `B2` / lyg2052、`B4` / lyg2103、`B6` / lyg2112 | 各8×A10080GB，分别承载历史V1、V2/V2b、V3；B2还保留路径烟测目录 `/var/tmp/chenyuhong/lingbot-path-smoke-20261020` |
| `a3` / lyg2084 | 分布式评测/消融中央调度与报告；各实验根见下节，workers按当轮cluster清单查询 |
| `B3` / lyg2077 | 早期baseline–5k评测；`/var/tmp/chenyuhong/robotwin2/evaluations/lingbot_vla2_20261016_10ep`，已迁移派发，原结果保留 |

## Checkpoint 与训练状态摘要

下表路径下的 `global_step_N` 指**实际保存并核验存在**的完整DCP；操作前重新检查，不从计划推断文件存在。

| 训练 | checkpoint位置与历史状态 |
| --- | --- |
| baseline 1k | a4：`R/checkpoints/train_clean_50k_20261015_0207/checkpoints/global_step_1000` |
| baseline 2k–9k（含增强源8k） | a4：`R/checkpoints/train_clean_50k_mbs16_resume1000_20261015/checkpoints/global_step_N` |
| baseline 10k / 11k | a4：`/mnt/cyh/lingbot_vla2_resume9000_20261017_123458/run/checkpoints/global_step_N`；两份已核验，原训练在11k保存后退出 |
| V1 / V2 / V3 | 根 `/mnt/cyh/lingbot_aug_resume8000_20261018/{v1,v2,v3_ORACLE}/run/checkpoints/global_step_N`；分别B2/B4/B6。V1在9211超时退出，9k保留；V2在8596退出，无正式新增checkpoint；V3由用户停止，9k/10k保留 |
| V2b | B4：`/mnt/cyh/lingbot_aug_v2b_resume8000_20261019/run/checkpoints/global_step_N`；9k/10k已核验。最近已记录快照为北京时间2026-10-20 01:28，服务active、10718/16000，之后状态必须重新查询 |

V2b服务为 `lingbot-aug-v2b-8000-16000-20261019.service`，日志 `/mnt/cyh/lingbot_aug_v2b_resume8000_20261019/logs/train.log`，查询入口 `Operations/aug-v2b-20261019/monitor.py`。旧handoff/续训/增强控制器多为一次性服务，**不要直接restart**；先查日志、当前进程和输出保护，再为新尝试选择新目录。历史1k/3k/4k/5k完整DCP迁移请求因目标未明确未执行，评测权重分发不等于完整DCP迁移。

## 已有评测与消融

- **训练步数对照**：baseline–9k共10000回合探索评测已完成，每模型1000回合；7k/8k/9k带录像复测3000回合也已完成。中央记录在a3的 `/var/tmp/chenyuhong/robotwin2/evaluations/lingbot_vla2_8k9k_20261017_10ep`；录像复测根 `/mnt/cyh/lingbot_eval_7k8k9k_saved_20261017_151155`。本地见 `Results/evaluation/`，其中部分目录仅为早期快照。
- **精度对照**：5k–9k做过FP32/BF16探索；10k/11k对照被用户停止，最终3143/4000（两FP32组和BF16-10k各1000、BF16-11k仅143）。FP32 vision eager与BF16 vision FA2存在内核差异，不能称只变dtype。远端根 `/mnt/cyh/lingbot_ablation_20261017_222248` 与 `/mnt/cyh/lingbot_eval_10k11k_precision_20261018`；本地 `Results/precision/`、`Operations/ablation/`。
- **执行步数k消融**：7k/8k/9k做过低k粗扫；k30/35/40/50细扫12000回合完成，后追加k33/34/36/37。H50、flow10，每次只执行前k步后重新观测，保留官方底层执行器，关闭策略融合。a3根 `V=/mnt/cyh/lingbot_ablation_20261017_222248/k_valid_v2`，SQLite `/var/tmp/chenyuhong/lingbot-ablation-20261017/k-valid-v2.sqlite`；最新记录的控制代码 `V/control/refine33343637-20261019/`。追加组完成状态需查 `V/reports/`，不要恢复更旧控制器。本地 `Results/ablation/`、`Operations/ablation/v2/`。
- **增强对照**：V1-9k、V3_ORACLE-9k/10k共3000回合已完成；V2b-9k/10k后续评测已启动，完成情况需重新查询。远端根分别 `/mnt/cyh/lingbot_eval_aug_v1v3_k35_20261019`、`/mnt/cyh/lingbot_eval_aug_v2b_k35_20261019`。均k35、每任务每设置10有效回合，非官方合规结论；本地 `Results/augmentation/` 仅存阶段快照，监控与细节在对应 `Operations/eval-aug-*/`。
- **失败诊断**：柜子无效场景、lift_pot/move_can_pot/click_bell及8k三任务k10/35/50录像比较，见 `Results/diagnostics/`。选定失败场景的复测不能代表全任务成功率。

所有报告保留分母、seed、场景hash、精度、attention和筛选协议；完成数不等于成功数，invalid_env与runtime_error不可混淆。报告/监控文件是时间点快照，实时step以日志为准，队列以该实验DB/报告为准；有活动租约时不直接重启协调器或清空DB。

## 必须遵守的操作边界

- 禁止扫描共享挂载 `/mnt*`、`/media` 全盘；只查已知项目路径。新增/修改共享挂载内容、修改其他用户文件或进程、更新共享环境，均须有明确授权；旧任务授权不自动覆盖新路径。
- 不删除或覆盖checkpoint、训练数据、输出、录像、TensorBoard及失败试跑产物；需要操作时先取得精确路径授权。不停止未知/他人任务，不按旧PID直接杀进程。
- 不读取或打印私钥、token、cookie等秘密。SG-RELAY仅提供连接，不暂存代码/数据/权重；RBS-PC不作为大资产中转盘。`fht-al` 没有本次明确授权不得连接。`pubuser`默认代码目录 `/media/pubuser/cyh`，未经授权不修改其 `/home`。
- 不向外部服务上传内部代码/数据/训练资产。向保护分支（main/master/yuhong等）提交或推送须获明确批准；不执行未经授权的破坏性Git操作，不把大训练资产上传Git。


## Deployment-pick-and-plug 分支范围

本分支承接用户明确授权的UR5e + Sharpa试管真机demo，使用T-Rex RGB/state/action数据；不纳入仿真赛道clean-only结果。
代码主副本在RBS-PC的本worktree。训练入口为Training/trex_lingbot/，资产位置见其中ASSETS.md；正式训练要求源demo级隔离与统计哈希验证，pilot仅用于短测。
保留官方checkpoint完整alignment架构和严格DCP恢复，禁止把模型子目录当完整训练checkpoint。共享环境不修改，大资产不入Git；真机执行桥接尚未完成。
