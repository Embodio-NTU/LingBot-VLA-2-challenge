# k37 复核最终归档

2026-10-20 从已经结束的 `review-fontfix1` 只读收集 480/480 回合，原始/组合 × 六任务 × clean/randomized × 各20个冻结 v1 seed。全为 valid，invalid_env、runtime_error、NaN/Inf 均为0，38.26239 episode GPUh；B1/a1/a3 完成161/161/158，控制器均已退出。没有补跑或与旧字体故障尝试拼接。

| 条件 | clean 成功率（95% CI） | randomized 成功率（95% CI） |
| --- | --- | --- |
| original k37 | 101/120 = 84.17% [78.33,90.00] | 36/120 = 30.00% [22.50,36.67] |
| combined k37 | 106/120 = 88.33% [82.50,93.33] | 38/120 = 31.67% [25.00,38.33] |

组合相对原始：clean +4.17pp，配对95% CI [−3.33,10.83]，11 gained/6 lost，exact McNemar p=0.332306；randomized +1.67pp [−3.33,6.67]，6/4，p=0.753906。任务等权，按 seed 配对，bootstrap1000/RNG20261017。clean 符合预登记的“未检出退化且点估计≥−5pp”规则，不能据此证明非劣或确定提升。

各格为成功数/20，同一设置两条件使用相同场景：

| task | clean 原始 | clean 组合 | randomized 原始 | randomized 组合 |
| --- | ---: | ---: | ---: | ---: |
| click_bell | 20 | 20 | 14 | 14 |
| click_alarmclock | 18 | 17 | 12 | 14 |
| hanging_mug | 12 | 16 | 1 | 1 |
| lift_pot | 20 | 20 | 1 | 0 |
| move_can_pot | 19 | 19 | 1 | 1 |
| place_can_basket | 12 | 14 | 7 | 8 |

这是设计阶段 C（代码名 `review`），不是全50任务阶段 D（历史代码名 `C-*`）。用户已决定结项，因而本次归档不执行历史 k35→k37 自动选参或下一阶段派发。默认保留最近 RTC/组合直接对照的 k35；k37 结果完整保留，不因默认选择而隐藏。

源运行在 B1/a1/a3 的 `/var/tmp/chenyuhong/rtc-20261020T024205Z-review-fontfix1`。`provenance.json` 保存计划/导出哈希、节点身份、完成标记与归档时间，`episodes.csv` 每回合一行并含原结果路径和 SHA256。`report.json` 保存全部配对指标和逐去噪步数值汇总。原录像、推理输出和逐步数值日志留在 worker；未新增代理视觉标签。旧失败尝试另见[字体故障记录](../review-font-incident-20261020/README.md)。
