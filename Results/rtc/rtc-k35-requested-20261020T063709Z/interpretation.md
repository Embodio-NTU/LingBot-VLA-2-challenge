# 用户指定 RTC k35 评测：完成与解释

2026-10-20 06:37 UTC（北京时间14:37）收齐240/240回合，clean/randomized各120，全部valid，invalid_env/runtime_error/NaN/Inf均0。20.29824 episode GPUh，不含模型启动和闲置。原始及组合参考为原表同8k/k35、每任务每设置20个相同v1 seed；240个RTC新回合不含此前桌面展示，完整覆盖、场景和模型元信息、报告SHA256已核验。

| 设置 | 原始 | 组合基线 | RTC β10/α1/d0 |
| --- | --- | --- | --- |
| clean | 101/120，84.17% [77.50,90.00] | 101/120，84.17% [78.33,90.00] | 101/120，84.17% [78.33,90.00] |
| randomized | 33/120，27.50% [21.67,34.17] | 38/120，31.67% [25.00,37.52] | 37/120，30.83% [24.17,37.50] |

RTC−原始：clean 0pp，配对95% CI [−5.83,+5.83]、6 gained/6 lost、exact McNemar p=1；randomized +3.33pp [0,+7.50]、5 gained/1 lost、p=0.21875。RTC−组合：clean 0pp [−6.67,+5.85]、8/8、p=1；randomized −0.83pp [−5,+3.33]、3/4、p=1。尚无足够证据确认RTC成功率提升或优于组合基线，未检出退化不证明非劣性。

六个任务的RTC clean成功数分别都等于原始，但hanging_mug/place_can_basket各有3 gained/3 lost，不是所有seed结果相同。randomized相对原始增量为basket +2成功、alarmclock/mug各+1，其余0。与组合相比，RTC clean的basket +5成功被mug −3、alarmclock/can_pot各−1抵消。逐任务差与CI/检验见task_comparison.md；所有逐任务检验为探索性，不进行多重比较后择优宣称显著。basket clean对组合bootstrap CI [5,50]pp但exact p=0.125，不能仅引用区间夸大证据。

RTC单次推理episode均值再平均为clean2.5703s/randomized2.6732s，原始1.1853/1.1821s，组合1.1815/1.1790s。约2.2倍推理开销尚未对应明确成功率收益。不同运行时段的系统负载可能影响耗时；同步仿真本身不计推理延迟造成的环境演化。

数值审计覆盖clean8110、randomized14910个去噪步。‖λg‖/‖v‖中位/P95/最大分别为0.0002038/0.009224/0.239014和0.0003308/0.016540/0.374479，非有限计数0。夹爪切换相对原始clean −0.0583/episode、randomized +0.2/episode，CI均含0；不能据此宣称抖动减少，次数受回合终止长度影响。

已知fast/grad动作专家内核不同，本次按用户限定240回合仅运行RTC，未另增grad_zero；因此比较的是部署配置效果，不能将变化单独归因于ΠGDM。此前真实连续性验收边界11.11%未达20%的事实不变。

完整视频与逐步日志保留在三worker原目录，后续视觉判断由用户进行。三节点均记录complete且本次RTC进程全部退出；B1当前其他GPU占用不属于本run，不处理。主campaign人工审批hold保持，没有启动下一阶段。
