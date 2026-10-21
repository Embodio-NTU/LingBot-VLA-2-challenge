# 历史输入实验索引

历史方案均为 **目标轨迹记忆**，不含历史图像。上一轮为10帧、间隔3步的相对驱动目标；2026-10-21的新v2采用稀疏96步窗口、共享FK、完整夹爪时钟及state/action双门控注入。实测末端位姿的时间尺度验证未通过两轮通用修正，按预登记后备规则切换；不能把目标轨迹记忆称为实测运动历史。

截至2026-10-20，A/B及C/D评测完成，最终核验4440条有效回合（含依赖诊断和统一推理条件的原8k参考）。**当前历史10k没有改善泛化**：D clean 86.6%对无历史10k的85.0%，差+1.6pp，95% CI [−1.2,+4.6]；randomized 31.8%对35.4%，差−3.6pp，CI [−6.6,−0.4]，精确McNemar p=0.0474。lift_pot randomized在C和D均未改善。完整统计已交付；664次randomized失败的全量连续录像分类尚未完成，报告只给出预定18回合概览的观察。所有训练只用2500条官方clean示范；randomized仅评测。这是专家可行性预筛的配对探索，不是官方10000回合成绩。

| 证据 | 用途 |
| --- | --- |
| [main合并与配置核验](main_integration_20261021/README.md) | 新v2专用两组配置与真实训练配置逐项一致；保留RTC/V6的合并验证及测试范围 |
| [v2训练前诊断](v2_signal_20261021/README.md) | 旧10k BF16舍入/逐层注意力、新特征信息量、真实URDF验收和全部clean逐offset归一化；不是新v2策略效果 |
| [v2编译统计修复](v2_compiled_metrics_20261021/README.md) | 修复编译器消除中间BF16舍入导致的日志偏差；第二轮A、真实8k双零门控和运动记录烟测证据 |
| [v2探针中断修复](v2_probe_repair_20261021/README.md) | 16→12批量视觉缓存根因、训练与离线检查解耦、冻结真实批次、原8k/旧10k资格测试与第三轮恢复 |
| [v2配对9k loss报告](v2_loss_20261021_final/README.md) | 两组完整1000步、8.5k/9k离线探针、六任务loss、双注入残差与ROG TensorBoard；尚未检出稳定的历史loss收益 |
| [最终效果报告](final_20261020/README.md) | 三方D比较、lift_pot等任务、C选择、依赖诊断、训练证据、录像样例及局限 |
| [50任务完整结果](final_20261020/all_tasks.md) | clean/randomized分别列出成功数、CI、配对胜负和检验 |
| [设计](../../docs/history_design.md)、[决策记录](../../docs/decision_log.md) | 当前输入、阈值、自动处置与所有方案变更 |
| [A恢复验收](stage_a_resume_20261019/README.md) | 回放/索引诊断、完整8k零初始化输出、梯度、保存恢复、在线协议 |
| [初次A报告](stage_a_20261019/README.md) | 保留早期失败、未完成验证与修正来源；不替代恢复验收 |
| [B训练进度](stage_b_20261019/README.md) | 第50步、9k checkpoint、曲线与残差范数；旧快照时点不代表当前状态 |
| [B训练完成](stage_b_final_20261020/summary.md) | 完整2000步、最终loss/梯度/残差曲线、9k/10k DCP与旧对照限制 |
| [旧baseline10k复用](control_reuse_20261020/README.md) | 完整checkpoint来源、旧训练标量、停止重复对照及随机状态限制 |
| [既有结果审计](existing_result_audit_20261020/README.md) | 哪些旧评测可复用、哪些只作不同协议参考 |
| [原8k回合复用](reused_episodes_20261020/README.md) | 冻结774个既有完成回合+226个补测，不按成功选择来源 |
| [种子审计](seed_audit_20261019/README.md) | C共享清单、SHA、现行有效性规则和RTC重叠 |
| [跨节点容量验收](capacity_20261020/README.md) | 同模型同场景全动作/噪声一致性，失败设施尝试也保留 |

主评测统一BF16、vision FA2、fixed-order MoE、H50/flow10、同步逐行执行，关闭策略平滑/融合/RTC。clean和randomized分别给出成功率、95% CI和配对检验；未检出退化不等于非劣性证明。原8k旧原子归约结果单独作历史补充。

完整checkpoint、原始数据、录像和运行日志保留远端时间戳目录；本索引所链接的JSON/CSV/报告是可审阅证据，不把推理导出误当作完整可恢复训练checkpoint。
