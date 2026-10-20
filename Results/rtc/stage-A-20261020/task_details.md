# 阶段 A 逐任务补充

每格为成功数 / 20；原清单与全部行不变。逐任务比较为探索性，无多重比较校正，不用于改变任务集或取代预登记总体选择。

| task | setting | original20 | combined20 | original35 | combined35 |
| --- | --- | ---: | ---: | ---: | ---: |
| click_alarmclock | clean | 5/20 | 11/20 | 18/20 | 19/20 |
| click_alarmclock | randomized | 11/20 | 10/20 | 11/20 | 12/20 |
| click_bell | clean | 1/20 | 12/20 | 20/20 | 20/20 |
| click_bell | randomized | 11/20 | 11/20 | 15/20 | 16/20 |
| hanging_mug | clean | 11/20 | 16/20 | 12/20 | 15/20 |
| hanging_mug | randomized | 2/20 | 2/20 | 0/20 | 2/20 |
| lift_pot | clean | 20/20 | 20/20 | 20/20 | 20/20 |
| lift_pot | randomized | 1/20 | 1/20 | 1/20 | 1/20 |
| move_can_pot | clean | 19/20 | 19/20 | 17/20 | 18/20 |
| move_can_pot | randomized | 1/20 | 1/20 | 1/20 | 1/20 |
| place_can_basket | clean | 15/20 | 14/20 | 14/20 | 9/20 |
| place_can_basket | randomized | 2/20 | 3/20 | 5/20 | 6/20 |

k20 clean 的较大改善集中在 bell（+11 个）、alarmclock（+6 个）、mug（+5 个）；k35 clean 的 basket −5 个被其他任务改善抵消。k35 randomized 的 +5 个净成功来自 alarmclock +1、bell +1、mug +2、basket +1，pot 两任务均无净变化。类别收益来源还需完整录像配对分类，不能从任务名推断。

## 额外指标的同 k 配对差

使用原始回合统计；计数受 episode 终止时间影响，不能直接解释为相同时间窗口的抖动频率。

| k | setting | metric | difference (95% CI) |
| --- | --- | --- | --- |
| 20 | clean | gripper_switches | -0.025 (-0.15, 0.133333) |
| 20 | clean | num_inference_calls | -3.325 (-5.15083, -1.44896) |
| 20 | clean | inference_total_s | -3.43622 (-5.59793, -1.21098) |
| 20 | clean | boundary_mean | -0.0156347 (-0.0162745, -0.0150022) |
| 20 | randomized | gripper_switches | -0.258333 (-0.558333, 8.67362e-20) |
| 20 | randomized | num_inference_calls | 0.0333333 (-0.917083, 0.975) |
| 20 | randomized | inference_total_s | 0.297675 (-1.12158, 1.7771) |
| 20 | randomized | boundary_mean | -0.0199687 (-0.0209063, -0.0190773) |
| 35 | clean | gripper_switches | -0.333333 (-0.591667, -0.0997917) |
| 35 | clean | num_inference_calls | 0.108333 (-0.783333, 0.983333) |
| 35 | clean | inference_total_s | -4.65213e-05 (-1.10453, 1.04378) |
| 35 | clean | boundary_mean | -0.0180809 (-0.0200282, -0.0160355) |
| 35 | randomized | gripper_switches | 0.4 (-0.1, 0.891875) |
| 35 | randomized | num_inference_calls | -0.575 (-1.225, 0.041875) |
| 35 | randomized | inference_total_s | -0.76772 (-1.57887, 0.00331442) |
| 35 | randomized | boundary_mean | -0.0231488 (-0.0245851, -0.0217391) |
