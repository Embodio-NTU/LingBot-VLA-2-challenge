# Results — 已有实验结果归档

本目录纳入版本控制。原有目录归档整理时已经存在的本地报告、结果和快照，没有刷新远端结果或重跑策略评测。新的代码验证记录单独放在 `smoke/`。
原始执行记录、脚本和源结果保留在 `../Operations/`；旧 reference 已完整移入 `../Operations/_archive/`。
原有归档文件的来源、SHA256 和提取方式见 [archive-manifest.json](archive-manifest.json)；新增烟测记录使用各自目录的验证清单。
归档时间不是实验完成时间；数据中的原始时间戳保持不变。未补齐的远端结果不能视为已经归档。

## 目录与数据范围

| 路径 | 内容与状态 |
| --- | --- |
| [smoke/trex-rgb-20261024/](smoke/trex-rgb-20261024/README.md) | 试管RGB/state/action：B6连续4步与严格恢复，模型/优化器全量tensor及四种RNG精确一致；单demo烟测 |
| [smoke/trex-branch-package-20261024/](smoke/trex-branch-package-20261024/README.md) | 本分支原生入口：7项CPU回归、8卡2步保存及2→4恢复，与连续对照输入/数值/最终状态精确一致 |
| [smoke/input-perturbation-20261021/](smoke/input-perturbation-20261021/README.md) | 状态噪声/丢弃、视觉 token 掩码、相对特征噪声；16 项新增 CPU 测试与 5 项 V6 回归通过，含单进程 DCP 迁移；尚未进行 8 卡训练验证 |
| [rtc/](rtc/README.md) | RTC/组合推理结项：六任务 A 960回合、k37复核480回合、用户指定RTC240回合；默认组合k35，后续阶段跳过 |
| [history/](history/README.md) | clean-only 目标轨迹记忆：A验收、B训练进度、旧baseline10k及评测回合复用证据；C/D状态以该索引为准 |
| `smoke/path-refactor-20261020/` | 路径重构后的 26 项 CPU 回归与五段 8×A100 训练/保存/恢复烟测，全部通过；非策略评测 |
| `evaluation/baseline-9k-final/` | baseline–9k 汇总，原快照 10000/10000；不是完整逐 episode 原始数据 |
| `evaluation/baseline-5k-snapshot/` | 早期合并汇总 6584/8000，包含 6k/7k；保留历史文件名，不是六种模型的最终结果 |
| `evaluation/6k-7k-snapshot/` | 早期 309/2000 快照，不能当作最终结果 |
| `evaluation/7k-8k-9k-recorded-snapshot/` | 录像复测早期 44/3000 快照 |
| `evaluation/step2000-historical/` | reference 中的历史 500 回合评测报告和权重导出/推理配置证据，非本轮复测 |
| `precision/task-review-20261018/` | 已有任务级精度报告、配对分析和源快照；范围以报告为准 |
| `precision/10k-11k-snapshot/` | 早期 57 回合完成状态，仅为进度快照，没有完整成功率表 |
| `ablation/8k-k10-k35-k50/` | 8k 的 k35/k50 配对结果及 k10 子集比较；含原始分析输入和 CSV |
| `ablation/k30-k35-k40-k50-before-refinement/` | 从追加 k33/34/36/37 前快照中提取分组汇总；保留原 groups 全部条目 |
| `augmentation/eval-aug-v1v3-20261019/` | 从本地监控提取 time/summary，阶段快照；即使其他记录称已完成，也不冒充最终汇总 |
| `augmentation/eval-aug-v2b-20261019/` | 从本地监控提取 time/summary，阶段快照 |
| `diagnostics/cabinet/` | 柜子任务失败分析，区分原始日志与诊断复测证据 |
| `diagnostics/*-k-20261019/` | lift_pot、move_can_pot、click_bell 单场景对比报告、验证结果和预览 |
| `diagnostics/8k-k10-k35-k50-video/` | 三任务 9 回合视频诊断清单与预览；MP4 本体仍在远端/Windows |
| `benchmarks/full-finetune-20261014/` | reference 中的训练性能报告和指标，不属于策略成功率评测 |

## 使用边界

- 完成数不等于成功数；保留每份报告的分母、seed、场景筛选和精度设置。
- 单场景诊断不代表全任务成功率；ORACLE 实验不能合并成普通基线或参赛结果。
- 原报告按字节归档，可能引用原机器路径或未归档的附件；这些引用仅作为历史来源，不能据此声称本目录包含附件。
- 本次保留原有文件名（含 latest），但这里都是固定归档副本，不随监控更新。后续导入新结果应建立新快照，避免覆盖。
