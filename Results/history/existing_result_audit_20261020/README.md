# 已有 Results 复用审计

按用户提醒，读取本工作副本和主项目Results索引及实际来源，核对已归档与远端最终记录，避免把早期快照当完整结果。仅写本历史工作副本；其他仓库/结果原样保留。

| 已有资产 | 可用范围 | 本轮使用 |
| --- | --- | --- |
| baseline10k完整DCP | 与本轮相同clean清单、归一化、训练超参，见control_reuse报告 | 直接复用checkpoint；已停止重复训练 |
| baseline10k BF16完整1000回合 | clean385/500、randomized189/500；k50、policy seed42、旧场景与推理实现 | 复用作历史参考，不替代本轮C/D k20/35、policy seed0 |
| 原8k k35完整1000回合 | clean443/500、randomized167/500；与本轮1000个seed及case SHA全相同 | 复用作旧内核历史参考、后续三方结果的补充对比 |
| k10/20粗扫和k30–50细扫 | 原精度/内核、部分粗扫不完整，含已撤回和excluded记录 | 复用任务选择、窗口假设及k平台背景，不重复运行整个消融 |
| baseline–9k汇总、三任务录像诊断 | 汇总不能代替逐episode配对，单场景不能代表全任务 | 引用已有观察，不从头重做 |
| 新增强8.5k–10k/专项11k结果 | checkpoint不同，且本地部分仅启动快照 | 不冒充baseline或本历史组 |

[逐项核对](compatibility.json)、[源文件SHA和旧10k逐回合](remote_inventory.json)、[同场景当前输出](current_fixture.json)。旧8k k35与本轮完全相同case与首flow noise下，adjust_bottle clean seed0的首行动作最大绝对差0.00196420355，动作数117→119。已知实现差异是原robby atomic归约与本轮robby_fixed_order_v1；这个单例证明输出不能按完全相同策略混用，不证明成功率差异大小或仅由内核导致。原8k新复测用于固定推理主比较；旧结果作为独立补充，不拼接。

旧10k评测源码episode.py逐行消费server全部50行、reset policy_seed42；manifest与server配置核实。其3143总记录包含其他精度/11k，不能当作3143条10kBF16结果。旧k库68324记录包含历史invalid、excluded与withdrawn，过滤后8k k35只有预期1000条；不使用总行数作为成功率分母。

本轮不重跑已存在的precision/k扫表，不修改seed或降低比较要求以凑可复用结果。当前可直接替代新增GPU工作的已有资产是旧10k checkpoint；尚未找到完全匹配当前固定归约推理与C种子的旧baseline10k回合。
