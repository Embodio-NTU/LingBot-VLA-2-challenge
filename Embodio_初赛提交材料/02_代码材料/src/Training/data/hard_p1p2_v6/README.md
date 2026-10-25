# P1/P2 高难 clean 训练集

这是官方 clean 数据的可复现加权索引，不复制视频或生成新轨迹。共 **48 tasks × 50 episodes = 2400 episodes，523440 帧**。

依据 ROG Windows 桌面 `RoboTwin_P1修改后_20261020_014051.xlsx` 的「任务结论」A/B 列：P1 45 行、35 个任务；P2 37 行、30 个任务；交集17个任务按P1归类。最终P1 35个，P2-only 13个。不会因某任务同时有 clean/random 行而重复计数。原表 SHA256：`b02bdcf21e76225fd28265cd055288e1fff484f470f25f5ce51c1ab930362134`。保留原行号/setting仅供来源核对，训练只读取 release clean seen 资产，不使用评测 episode ID 或 randomized 图像。

P2-only：adjust_bottle、blocks_ranking_rgb、grab_roller、move_pillbottle_pad、move_playingcard_away、place_bread_basket、place_burger_fries、place_empty_cup、place_object_scale、place_object_stand、place_shoe、press_stapler、stack_blocks_two。其余35个为P1；官方50任务中只排除未出现在P1/P2集合内的shake_bottle与shake_bottle_horizontally。

| 文件 | 内容 |
| --- | --- |
| tasks.txt | 去重、固定顺序的48任务训练列表 |
| manifest.json | 原表来源行、分层、任务/episode概率、帧区间、seen指令哈希、语义标签及匹配计数 |
| task_weights.csv | 可直接查看的任务权重、概率、帧数和语义覆盖 |
| summary.json | 集合大小和各层采样预算 |

## 权重定义

P1/P2 每任务基础权重4:1（实现默认值，可在复核后重新生成）。P1总预算140/153=91.5033%，P2为13/153=8.4967%。先在各层内按操作类别频次作平方根逆频率修正，修正限制在[0.8,1.25]，并重新归一化到原层预算。每个P1任务最终权重仍至少是每个P2任务的2.51倍，详见CSV。操作类别是代码里明确列出的抓取、放置、排序堆叠、交接、工具操作等，不是失败类型。

每任务内，先给50条episode等概率，再按目标物体类别和颜色签名频次作温和修正；两个因素取几何平均、最终仍限于[0.8,1.25]，并在该任务内归一化。因此语义因素不会改变任务或P1/P2层总预算。帧概率为 `task_probability × episode_conditional_probability / episode_length`，避免长轨迹被隐式加权。

语义标签来自已经验证哈希的全部clean `seen`指令，通过可复核的词表/分句规则提取。颜色指描述中的主色或多色签名，**不是视觉真值标签**，不通过图像模型猜颜色；目标与放置目的地尽量分开，未能提取的保留`unspecified`。55条episode没有可用颜色标签，不执行颜色修正；物体类别均有识别结果。多物体任务保留联合颜色描述，不强制单色。字段`category_evidence`、`color_evidence`保留匹配次数。该启发式可能受表述差异影响，因此只给予低优先级、有界修正。

全局按这些概率有放回采样，再按rank交错分发；任务列表不重复，重复抽到同一帧是显式重采样的结果。训练每次进入新epoch改变抽样种子。采样器保存epoch/游标/manifest哈希/rank/seed，恢复时不接受不同配置。实际训练数据坏样本会报错，不用随机替换绕过权重。

## 重建

在数据主机的已有训练环境，用 `Training/hard_tasks/export_clean.py --root <lingbot-root> --repo <repo>` 导出小型clean元数据JSON，再运行：

```bash
python Training/hard_tasks/build.py --workbook /path/to/tasks.xlsx --clean /path/to/clean-semantics.json
```

原表和完整seen文本只保留在本地`Operations/hard-p1p2-v6-20261021/`。训练启动不依赖Excel解析库或该运维目录。
