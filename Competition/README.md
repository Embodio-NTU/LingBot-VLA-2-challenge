# LingBot VLA 2 Competition

从原 `references/Lingbot_Challenge_Training-data_augment` 抽出的赛事资源入口。原 reference 已转存到 Git 忽略的 `Operations/_archive/references-20261020/`，不再作为开发入口；本目录将官方来源、固定版本源码与本项目生成的索引区分记录。

| 需要查什么 | 入口 | 本地包含什么 |
| --- | --- | --- |
| 赛制、训练范围、提交要求 | [Rules](Rules/README.md) | 用户提供的赛题信息整理、公开规则解读摘要、提交目录说明 |
| 指定预训练 baseline | [Baseline](Baseline/README.md) | 固定 revision、文件大小/hash、下载源；不含实际权重 |
| 50-task clean 训练数据 | [Data](Data/README.md) | 50 个 ZIP 清单、任务名、历史 2500-episode 哈希索引；不含实际数据 |
| 官方训练代码与 example | [Code](Code/README.md) | 上游完整 358 文件源码快照，保留 LICENSE 和依赖结构 |
| 仿真与评测资源 | [Evaluation](Evaluation/README.md) | 上游评测入口、仿真素材清单；不含素材 ZIP |
| 来源与完整性 | [Provenance](Provenance/README.md) | reference commit、上游 commit、逐文件哈希与公开 API 核验 |

## 赛事约束与版本

指定基座为 `robbyant/lingbot-vla-v2-6b`；训练集为 Aloha-AgileX **50 tasks × 50 clean episodes = 2500**，禁止 randomized 参与训练。正式评测为 **50 tasks × 2 settings × 100 = 10000** 次，已有 10-episode 探索评测不能视为完成此标准。

| 资产 | 本项目固定的版本 |
| --- | --- |
| 官方源码 | `be969b8fd117fb70550c5d4bf4bc328211b5b1b6` |
| 指定基座的 HF 快照 | `11c703bf6a5c1f45b3b69168482da11fdbba53d7` |
| RoboTwin2.0 数据快照 | `3dc3b798668feb99ac61cc9086d84cbcc3d79186` |

赛事指定资源仓库；上述 commit/revision 是本项目为复现固定的快照，不代表主办方强制指定这些版本。公开 API 已核验源码 358 文件、基座 23 项文件元数据、50 个 clean ZIP 元数据一致；未下载二进制进行重新校验。

**上游 example 使用 clean + randomized 混合训练。** 其训练列表、默认归一化统计和评测 checkpoint 示例不可直接视为比赛配置。团队的 clean-only 训练配置见 [Training](../Training/README.md)，实际增强见 [Augmentation](../Augmentation/README.md)；本目录上游代码保留原样。

本次还核对了 [规则解读帖](https://tianchi.aliyun.com/forum/post/1081761) 的公开正文（API 最后修改时间 `2026-10-19 22:22:49`，时区未声明）。原文包含明确的图像增强白名单与黑名单；见 [规则入口](Rules/README.md)。官方提交模板 ZIP 尚未取得。
