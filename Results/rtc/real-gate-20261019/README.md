# 真实连续推理验收：RTC 未通过，切换组合基线

固定8k、k35、三个任务×两设置×各3回合，18个episode共40对连续观测；manifest SHA256 `d5b0bb3a289e7f8deae2ac81ca39ef0c664a968be33f0e4e2472fdc4abf33544`。β10复用同一manifest字节，未按成功或引导效果选样。

| β | weighted overlap MSE下降 | boundary RMSE下降 | NaN/Inf | ‖λg‖/‖v‖ 中位 / P95 / 最大 |
| --- | ---: | ---: | ---: | --- |
| 5 | 16.33% | 6.91% | 0 | 0.000446569 / 0.0206585 / 0.120131 |
| 10 | 23.10% | 11.11% | 0 | 0.000566459 / 0.0251617 / 0.259465 |

两项paired delta的95% CI上界均小于0，但预登记要求两项都至少下降20%。β10边界仅11.11%，故未通过；统计显著不替代效应量门槛。参考为同内核grad_zero；对original及每task-setting的结果见JSON。按episode聚类，task-setting等权，bootstrap1000，RNG20261017。

复核负时间符号、lambda换元、W一次、实际e与step差、缓存块及normalization/noise hash均未发现错误；有界复测只改β5→10，属于调参而非已证实缺陷修复。当前证据不支持继续增大β或改dtype/grid。按D012预登记回退：后续移除RTC与其grad_zero归因组，保留original和combined完成A、k37复核及门槛允许的全量C；B的RTC超参网格不再适用，明确记为不执行。

这些验收不能证明RTC闭环成功率变差，也不能证明单帧意图歧义假设；只说明本实现/模型/采样设置未达到预先固定的连续性门槛。代码与失败结果保留，无硬覆盖。

证据B1：`/var/tmp/chenyuhong/rtc-fixtures-20261019T205226Z`、`rtc-real-gate-20261019T210154Z`、`rtc-real-gate-20261019T211846Z`（均位于`/var/tmp/chenyuhong/`）。
