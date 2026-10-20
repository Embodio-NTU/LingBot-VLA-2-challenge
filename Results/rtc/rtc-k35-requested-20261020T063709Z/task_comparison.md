# RTC k35：与原表相同设置的六任务成功率

8k / k35 / BF16 / vision FA2 / H50 / flow10。RTC β10、α1、d0；每任务 clean/randomized 各20个共享v1 seed，与阶段A原始/组合基线逐seed、场景hash配对。

RTC为本次240个新回合；两种参考复用原表k35的480行。此前人工展示回合不混入。跨动作专家内核差异已知：本表比较实际部署配置，不能将差值全归于引导。不进行代理视觉判定、不自动进入下一阶段。

| task | setting | 原始 | 组合基线 | RTC | RTC−原始 pp | RTC−组合 pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| click_bell | clean | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 | +0.0 |
| click_bell | randomized | 15/20 (75.0%) | 16/20 (80.0%) | 15/20 (75.0%) | +0.0 | -5.0 |
| click_alarmclock | clean | 18/20 (90.0%) | 19/20 (95.0%) | 18/20 (90.0%) | +0.0 | -5.0 |
| click_alarmclock | randomized | 11/20 (55.0%) | 12/20 (60.0%) | 12/20 (60.0%) | +5.0 | +0.0 |
| hanging_mug | clean | 12/20 (60.0%) | 15/20 (75.0%) | 12/20 (60.0%) | +0.0 | -15.0 |
| hanging_mug | randomized | 0/20 (0.0%) | 2/20 (10.0%) | 1/20 (5.0%) | +5.0 | -5.0 |
| lift_pot | clean | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 | +0.0 |
| lift_pot | randomized | 1/20 (5.0%) | 1/20 (5.0%) | 1/20 (5.0%) | +0.0 | +0.0 |
| move_can_pot | clean | 17/20 (85.0%) | 18/20 (90.0%) | 17/20 (85.0%) | +0.0 | -5.0 |
| move_can_pot | randomized | 1/20 (5.0%) | 1/20 (5.0%) | 1/20 (5.0%) | +0.0 | +0.0 |
| place_can_basket | clean | 14/20 (70.0%) | 9/20 (45.0%) | 14/20 (70.0%) | +0.0 | +25.0 |
| place_can_basket | randomized | 5/20 (25.0%) | 6/20 (30.0%) | 7/20 (35.0%) | +10.0 | +5.0 |

## 配对差值与检验

| task / setting | 参考 | 差值 pp [95% CI] | gained / lost | exact McNemar p |
| --- | --- | --- | --- | ---: |
| click_bell/clean | original | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| click_bell/clean | combined | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| click_bell/randomized | original | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| click_bell/randomized | combined | -5.0 [-15.0, 0.0] | 0 / 1 | 1 |
| click_alarmclock/clean | original | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| click_alarmclock/clean | combined | -5.0 [-15.1, 0.0] | 0 / 1 | 1 |
| click_alarmclock/randomized | original | +5.0 [0.0, 15.0] | 1 / 0 | 1 |
| click_alarmclock/randomized | combined | +0.0 [-15.0, 15.0] | 1 / 1 | 1 |
| hanging_mug/clean | original | +0.0 [-25.0, 20.1] | 3 / 3 | 1 |
| hanging_mug/clean | combined | -15.0 [-40.0, 10.0] | 2 / 5 | 0.453125 |
| hanging_mug/randomized | original | +5.0 [0.0, 15.0] | 1 / 0 | 1 |
| hanging_mug/randomized | combined | -5.0 [-15.0, 0.0] | 0 / 1 | 1 |
| lift_pot/clean | original | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| lift_pot/clean | combined | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| lift_pot/randomized | original | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| lift_pot/randomized | combined | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| move_can_pot/clean | original | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| move_can_pot/clean | combined | -5.0 [-15.0, 0.0] | 0 / 1 | 1 |
| move_can_pot/randomized | original | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| move_can_pot/randomized | combined | +0.0 [0.0, 0.0] | 0 / 0 | 1 |
| place_can_basket/clean | original | +0.0 [-25.0, 25.0] | 3 / 3 | 1 |
| place_can_basket/clean | combined | +25.0 [5.0, 50.0] | 6 / 1 | 0.125 |
| place_can_basket/randomized | original | +10.0 [-10.0, 30.0] | 3 / 1 | 0.625 |
| place_can_basket/randomized | combined | +5.0 [-10.0, 20.0] | 2 / 1 | 1 |

bootstrap1000、RNG20261017，配对seed；整体任务等权、clean/randomized分开。逐任务检验为探索性，未校正多重比较。valid用于成功率分母；invalid_env/runtime_error及缺失配对单列于report.json。未检出退化不等于非劣性证明。分类和视觉结论由用户决定。
