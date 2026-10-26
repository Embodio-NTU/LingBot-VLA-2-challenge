# P1/P2 高难 clean 训练集

这是官方 clean 数据的可复现加权索引，不复制视频或生成新轨迹。共 **48 tasks × 50 episodes = 2400 episodes，523440 帧**。

任务分档结合官方 clean 演示自身统计量与人工对已有 `seen` 指令任务语义的分类，固定为 P1 35 个任务、P2 13 个任务。P1/P2 表示训练采样优先级；任务集合、分档及最终概率以本目录的 `manifest.json` 为准。所有任务仅引用 release clean 资产，每任务 50 条原演示，不生成或添加轨迹。

P2：adjust_bottle、blocks_ranking_rgb、grab_roller、move_pillbottle_pad、move_playingcard_away、place_bread_basket、place_burger_fries、place_empty_cup、place_object_scale、place_object_stand、place_shoe、press_stapler、stack_blocks_two。其余35个为P1；本阶段不采样shake_bottle与shake_bottle_horizontally，10500之后恢复50任务覆盖。

| 文件 | 内容 |
| --- | --- |
| tasks.txt | 去重、固定顺序的48任务训练列表 |
| manifest.json | clean 数据来源说明、固定分层、任务/episode概率、帧区间、seen指令哈希、语义标签及匹配计数 |
| task_weights.csv | 可直接查看的任务权重、概率、帧数和语义覆盖 |
| summary.json | 集合大小和各层采样预算 |

## 权重定义

P1/P2 每任务基础权重4:1（本提交固定值）。P1总预算140/153=91.5033%，P2为13/153=8.4967%。先在各层内按操作类别频次作平方根逆频率修正，修正限制在[0.8,1.25]，并重新归一化到原层预算。每个P1任务最终权重仍至少是每个P2任务的2.51倍，详见CSV。操作类别由 manifest 的 `family` 字段明确记录，包括抓取、放置、排序堆叠、交接、工具操作等。

每任务内，先给50条episode等概率，再按目标物体类别和颜色签名频次作温和修正；两个因素取几何平均、最终仍限于[0.8,1.25]，并在该任务内归一化。因此语义因素不会改变任务或P1/P2层总预算。帧概率为 `task_probability × episode_conditional_probability / episode_length`，避免长轨迹被隐式加权。

语义标签来自已经验证哈希的全部clean `seen`指令，通过可复核的词表/分句规则提取。颜色指描述中的主色或多色签名，**不是视觉真值标签**，不通过图像模型猜颜色；目标与放置目的地尽量分开，未能提取的保留`unspecified`。55条episode没有可用颜色标签，不执行颜色修正；物体类别均有识别结果。多物体任务保留联合颜色描述，不强制单色。字段`category_evidence`、`color_evidence`保留匹配次数。该启发式可能受表述差异影响，因此只给予低优先级、有界修正。

全局按这些概率有放回采样，再按rank交错分发；任务列表不重复，重复抽到同一帧是显式重采样的结果。训练每次进入新epoch改变抽样种子。采样器保存epoch/游标/manifest哈希/rank/seed，恢复时不接受不同配置。实际训练数据坏样本会报错，不用随机替换绕过权重。

## 复现方式

提交包直接固定并提供最终 `manifest.json` 及任务清单、权重表和全部来源指令哈希。训练通过包内 `src/Training/hard_tasks/validate.py` 对实际 LeRobot episode 数、帧区间及指令来源作校验，由 `sampler.py` 使用固定概率；无需开发仓库或额外的分档生成程序。clean 数据转换命令见 [数据准备说明](../../../../assets/README.md)。

原始 `seen` 文本从固定官方 clean release 中取得；训练使用固定 manifest，保持原动作标签与数据边界。任务级优先级、操作类别平衡、任务内语义平衡分别按上述预算生效。
