# RTC 与组合推理实验归档

本轮实验按用户决定于 2026-10-20 结项，跳过后续阶段。推理封装默认 **combined / k35 / 8k**，RTC 可显式选用。使用方式见 [RTC](../../RTC/README.md)，最终结论见 [结项报告](final-20261020/README.md)。原始权重和录像留在既有存储，不上传 Git。

| 记录 | 范围 |
| --- | --- |
| [正确性与性能](correctness-20261020/README.md) | CPU/真实模型验证、内核差异、A100 耗时和显存；历史时间点记录 |
| [真实连续观测验收](real-gate-20261019/README.md) | 18 回合、40 对连续推理；RTC 边界改善未达预登记门槛 |
| [共享 seed v1](shared-seeds-v1-20261019/README.md) / [v1p1](shared-seeds-v1p1-20261019/README.md) | 清单、来源、哈希；本轮比较使用 v1 |
| [阶段 A](stage-A-20261020/README.md) | 原始/组合 × k20/35，六任务两设置，960 回合 |
| [A 失败分类](stage-A-categories-20261020/README.md) | 353 个 randomized 失败；代理草稿、177 个 uncertain，不是用户验收 |
| [k37 最终复核](review-k37-final-20261020/interpretation.md) | 原始/组合，480 回合完整收尾；本次只归档，没有重跑 |
| [字体故障旧尝试](review-font-incident-20261020/README.md) | 36 valid、13 runtime_error、431 未执行；不混入成功率比较 |
| [RTC k35 对照](rtc-k35-requested-20261020T063709Z/interpretation.md) | 用户指定 240 RTC 回合，与 A 的 480 条同 seed 参考配对 |
| [桌面录像对比](manual-visual-20261020/README.md) | 三任务 × 两模式各一回合，独立展示，不混入统计 |
| [人工监督交接](supervision-handoff-20261020/README.md) | 当时未完成门槛与视觉检查交接；后续由用户判断 |

`video-review-*`、`review-video-*` 保留代理标签及独立更正链。旧报告中的“待完成”“继续下一阶段”是当时状态；本索引与结项报告说明最终状态，不重写历史结果。逐回合 CSV、配置、场景 hash、配对 CI 和检验随各报告保存；这些专家预筛配对探索不等于官方 50 任务 × 两设置 × 100 回合评测。
