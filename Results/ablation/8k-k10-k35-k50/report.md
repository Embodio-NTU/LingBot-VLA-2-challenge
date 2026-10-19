# 8k checkpoint：k=35 / 50 细粒度对比及 k=10 配对子集

数据快照：2026-10-19T22:26:47.136279+08:00。只读取当前完成记录；历史 invalid_env 不计入成功率。

## 二阶段 k=35 与 k=50

每任务每设置10回合，共1000对。每对的实际 seed、场景 SHA256、policy seed、精度、attention、H、flow steps 一致。全部 valid。

| setting | task | k=50 成功/10 | k=35 成功/10 | 净增回合 | 失败→成功 seed | 成功→失败 seed |
|---|---|---:|---:|---:|---|---|
| clean | click_bell | 0/10 | 10/10 | +10 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 | — |
| clean | click_alarmclock | 2/10 | 10/10 | +8 | 1, 3, 5, 6, 7, 8, 9, 10 | — |
| clean | dump_bin_bigbin | 8/10 | 10/10 | +2 | 16, 32 | — |
| clean | hanging_mug | 7/10 | 9/10 | +2 | 0, 2, 7 | 10 |
| clean | place_a2b_right | 8/10 | 10/10 | +2 | 5, 8 | — |
| clean | place_bread_basket | 8/10 | 10/10 | +2 | 0, 1 | — |
| clean | beat_block_hammer | 9/10 | 10/10 | +1 | 4 | — |
| clean | blocks_ranking_rgb | 8/10 | 9/10 | +1 | 5 | — |
| clean | blocks_ranking_size | 9/10 | 10/10 | +1 | 2 | — |
| clean | move_playingcard_away | 9/10 | 10/10 | +1 | 2 | — |
| clean | place_dual_shoes | 7/10 | 8/10 | +1 | 11 | — |
| clean | place_phone_stand | 9/10 | 10/10 | +1 | 0 | — |
| clean | adjust_bottle | 10/10 | 10/10 | +0 | — | — |
| clean | grab_roller | 10/10 | 10/10 | +0 | — | — |
| clean | handover_block | 10/10 | 10/10 | +0 | — | — |
| clean | handover_mic | 10/10 | 10/10 | +0 | — | — |
| clean | lift_pot | 10/10 | 10/10 | +0 | — | — |
| clean | move_can_pot | 9/10 | 9/10 | +0 | — | — |
| clean | open_laptop | 10/10 | 10/10 | +0 | — | — |
| clean | pick_diverse_bottles | 10/10 | 10/10 | +0 | — | — |
| clean | pick_dual_bottles | 10/10 | 10/10 | +0 | — | — |
| clean | place_a2b_left | 8/10 | 8/10 | +0 | — | — |
| clean | place_burger_fries | 10/10 | 10/10 | +0 | — | — |
| clean | place_can_basket | 7/10 | 7/10 | +0 | 5 | 11 |
| clean | place_cans_plasticbox | 10/10 | 10/10 | +0 | — | — |
| clean | place_empty_cup | 10/10 | 10/10 | +0 | — | — |
| clean | place_fan | 9/10 | 9/10 | +0 | 9 | 1 |
| clean | place_mouse_pad | 9/10 | 9/10 | +0 | — | — |
| clean | place_object_stand | 10/10 | 10/10 | +0 | — | — |
| clean | place_shoe | 10/10 | 10/10 | +0 | — | — |
| clean | press_stapler | 10/10 | 10/10 | +0 | — | — |
| clean | put_object_cabinet | 6/10 | 6/10 | +0 | — | — |
| clean | rotate_qrcode | 9/10 | 9/10 | +0 | — | — |
| clean | scan_object | 9/10 | 9/10 | +0 | — | — |
| clean | shake_bottle | 10/10 | 10/10 | +0 | — | — |
| clean | shake_bottle_horizontally | 10/10 | 10/10 | +0 | — | — |
| clean | stack_blocks_two | 9/10 | 9/10 | +0 | — | — |
| clean | turn_switch | 8/10 | 8/10 | +0 | 3 | 4 |
| clean | move_pillbottle_pad | 10/10 | 9/10 | -1 | — | 2 |
| clean | place_bread_skillet | 10/10 | 9/10 | -1 | — | 25 |
| clean | place_container_plate | 10/10 | 9/10 | -1 | — | 9 |
| clean | place_object_basket | 10/10 | 9/10 | -1 | — | 5 |
| clean | stack_bowls_three | 9/10 | 8/10 | -1 | — | 16 |
| clean | stack_bowls_two | 10/10 | 9/10 | -1 | — | 11 |
| clean | move_stapler_pad | 5/10 | 3/10 | -2 | 5 | 0, 9, 11 |
| clean | open_microwave | 7/10 | 5/10 | -2 | — | 6, 10 |
| clean | place_object_scale | 10/10 | 8/10 | -2 | — | 6, 12 |
| clean | stack_blocks_three | 6/10 | 4/10 | -2 | 6 | 1, 2, 7 |
| clean | stamp_seal | 8/10 | 6/10 | -2 | 1, 9 | 0, 4, 14, 15 |
| clean | put_bottles_dustbin | 8/10 | 5/10 | -3 | — | 3, 10, 13 |
| randomized | place_can_basket | 0/10 | 5/10 | +5 | 5, 6, 9, 11, 12 | — |
| randomized | place_cans_plasticbox | 6/10 | 10/10 | +4 | 4, 5, 9, 13 | — |
| randomized | place_object_stand | 5/10 | 9/10 | +4 | 1, 2, 5, 9 | — |
| randomized | click_bell | 6/10 | 9/10 | +3 | 1, 2, 7, 11 | 9 |
| randomized | put_bottles_dustbin | 0/10 | 2/10 | +2 | 7, 9 | — |
| randomized | beat_block_hammer | 0/10 | 1/10 | +1 | 4 | — |
| randomized | click_alarmclock | 5/10 | 6/10 | +1 | 4, 14 | 2 |
| randomized | dump_bin_bigbin | 2/10 | 3/10 | +1 | 14 | — |
| randomized | lift_pot | 0/10 | 1/10 | +1 | 5 | — |
| randomized | place_burger_fries | 6/10 | 7/10 | +1 | 3 | — |
| randomized | place_fan | 1/10 | 2/10 | +1 | 10 | — |
| randomized | put_object_cabinet | 0/10 | 1/10 | +1 | 157 | — |
| randomized | adjust_bottle | 4/10 | 4/10 | +0 | — | — |
| randomized | handover_block | 0/10 | 0/10 | +0 | — | — |
| randomized | handover_mic | 0/10 | 0/10 | +0 | — | — |
| randomized | hanging_mug | 0/10 | 0/10 | +0 | — | — |
| randomized | move_can_pot | 0/10 | 0/10 | +0 | — | — |
| randomized | move_playingcard_away | 6/10 | 6/10 | +0 | 4 | 11 |
| randomized | open_laptop | 0/10 | 0/10 | +0 | — | — |
| randomized | pick_dual_bottles | 6/10 | 6/10 | +0 | — | — |
| randomized | place_a2b_left | 0/10 | 0/10 | +0 | — | — |
| randomized | place_bread_skillet | 8/10 | 8/10 | +0 | — | — |
| randomized | place_object_basket | 3/10 | 3/10 | +0 | 7 | 15 |
| randomized | place_object_scale | 5/10 | 5/10 | +0 | 10 | 2 |
| randomized | press_stapler | 3/10 | 3/10 | +0 | — | — |
| randomized | rotate_qrcode | 0/10 | 0/10 | +0 | — | — |
| randomized | scan_object | 5/10 | 5/10 | +0 | 9, 48 | 22, 34 |
| randomized | shake_bottle | 9/10 | 9/10 | +0 | — | — |
| randomized | shake_bottle_horizontally | 9/10 | 9/10 | +0 | — | — |
| randomized | stack_blocks_two | 6/10 | 6/10 | +0 | 11 | 7 |
| randomized | stack_bowls_three | 2/10 | 2/10 | +0 | 0 | 5 |
| randomized | turn_switch | 0/10 | 0/10 | +0 | — | — |
| randomized | blocks_ranking_size | 1/10 | 0/10 | -1 | — | 12 |
| randomized | move_pillbottle_pad | 2/10 | 1/10 | -1 | 1 | 2, 10 |
| randomized | move_stapler_pad | 1/10 | 0/10 | -1 | — | 1 |
| randomized | open_microwave | 1/10 | 0/10 | -1 | — | 30 |
| randomized | pick_diverse_bottles | 2/10 | 1/10 | -1 | — | 24 |
| randomized | place_bread_basket | 9/10 | 8/10 | -1 | — | 7 |
| randomized | place_dual_shoes | 1/10 | 0/10 | -1 | — | 0 |
| randomized | place_empty_cup | 4/10 | 3/10 | -1 | 10 | 6, 8 |
| randomized | place_mouse_pad | 2/10 | 1/10 | -1 | — | 2 |
| randomized | place_shoe | 7/10 | 6/10 | -1 | — | 7 |
| randomized | stack_blocks_three | 4/10 | 3/10 | -1 | 8 | 5, 7 |
| randomized | stamp_seal | 1/10 | 0/10 | -1 | — | 16 |
| randomized | blocks_ranking_rgb | 8/10 | 6/10 | -2 | — | 6, 8 |
| randomized | place_container_plate | 7/10 | 5/10 | -2 | 8 | 1, 2, 3 |
| randomized | place_phone_stand | 2/10 | 0/10 | -2 | — | 2, 12 |
| randomized | stack_bowls_two | 6/10 | 4/10 | -2 | — | 1, 5 |
| randomized | grab_roller | 9/10 | 6/10 | -3 | — | 3, 9, 12 |
| randomized | place_a2b_right | 4/10 | 1/10 | -3 | — | 1, 5, 8 |

## k=10 与二阶段 k=35/50 的共同场景子集

k=10 仅有中途停止的 clean 粗扫结果，无 randomized。239个共同任务/seed 中，1个场景 SHA256 不同已排除；以下238个回合跨50任务，全部使用相同实际 seed/场景 SHA256 和推理配置。各任务4–5回合，不能与上方500回合总体率直接混用。

| task | 配对回合数 | k=10 成功 | k=35 成功 | k=50 成功 | k=35 相对10净增 |
|---|---:|---:|---:|---:|---:|
| click_alarmclock | 5 | 0 | 5 | 2 | +5 |
| click_bell | 5 | 0 | 5 | 0 | +5 |
| place_burger_fries | 5 | 0 | 5 | 5 | +5 |
| place_cans_plasticbox | 5 | 0 | 5 | 5 | +5 |
| hanging_mug | 5 | 1 | 5 | 3 | +4 |
| place_mouse_pad | 5 | 0 | 4 | 4 | +4 |
| dump_bin_bigbin | 5 | 2 | 5 | 4 | +3 |
| handover_block | 5 | 2 | 5 | 5 | +3 |
| place_a2b_right | 5 | 2 | 5 | 4 | +3 |
| stack_blocks_two | 4 | 1 | 4 | 4 | +3 |
| move_can_pot | 5 | 3 | 5 | 5 | +2 |
| place_a2b_left | 5 | 3 | 5 | 5 | +2 |
| place_bread_basket | 5 | 3 | 5 | 3 | +2 |
| place_empty_cup | 5 | 3 | 5 | 5 | +2 |
| beat_block_hammer | 5 | 4 | 5 | 4 | +1 |
| move_playingcard_away | 5 | 4 | 5 | 4 | +1 |
| place_bread_skillet | 5 | 4 | 5 | 5 | +1 |
| place_fan | 5 | 3 | 4 | 5 | +1 |
| place_object_scale | 5 | 4 | 5 | 5 | +1 |
| place_object_stand | 5 | 4 | 5 | 5 | +1 |
| place_phone_stand | 5 | 4 | 5 | 4 | +1 |
| place_shoe | 5 | 4 | 5 | 5 | +1 |
| press_stapler | 5 | 4 | 5 | 5 | +1 |
| scan_object | 4 | 3 | 4 | 4 | +1 |
| stack_blocks_three | 4 | 0 | 1 | 3 | +1 |
| adjust_bottle | 4 | 4 | 4 | 4 | +0 |
| blocks_ranking_rgb | 5 | 5 | 5 | 5 | +0 |
| blocks_ranking_size | 5 | 5 | 5 | 4 | +0 |
| grab_roller | 5 | 5 | 5 | 5 | +0 |
| handover_mic | 5 | 5 | 5 | 5 | +0 |
| lift_pot | 5 | 5 | 5 | 5 | +0 |
| move_pillbottle_pad | 5 | 4 | 4 | 5 | +0 |
| open_laptop | 5 | 5 | 5 | 5 | +0 |
| open_microwave | 5 | 2 | 2 | 4 | +0 |
| pick_diverse_bottles | 5 | 5 | 5 | 5 | +0 |
| pick_dual_bottles | 5 | 5 | 5 | 5 | +0 |
| place_can_basket | 5 | 3 | 3 | 2 | +0 |
| place_container_plate | 5 | 5 | 5 | 5 | +0 |
| put_bottles_dustbin | 5 | 3 | 3 | 4 | +0 |
| put_object_cabinet | 4 | 2 | 2 | 2 | +0 |
| rotate_qrcode | 4 | 3 | 3 | 3 | +0 |
| shake_bottle | 4 | 4 | 4 | 4 | +0 |
| shake_bottle_horizontally | 4 | 4 | 4 | 4 | +0 |
| stack_bowls_three | 4 | 3 | 3 | 3 | +0 |
| stack_bowls_two | 4 | 4 | 4 | 4 | +0 |
| stamp_seal | 4 | 2 | 2 | 3 | +0 |
| turn_switch | 4 | 4 | 4 | 3 | +0 |
| move_stapler_pad | 5 | 3 | 2 | 2 | -1 |
| place_dual_shoes | 5 | 4 | 3 | 3 | -1 |
| place_object_basket | 5 | 5 | 4 | 5 | -1 |

配对汇总：{"n": 238, "tasks": 50, "excluded": [{"task": "adjust_bottle", "seed": 0, "mismatched_fields": ["case_sha256"]}], "successes": {"10": 157, "35": 213, "50": 202}, "k35_vs10": {"gain": 64, "loss": 8, "up_tasks": 25, "down_tasks": 3, "same_tasks": 22}, "k50_vs10": {"gain": 56, "loss": 11, "up_tasks": 24, "down_tasks": 5, "same_tasks": 21}}

每任务二阶段只有10回合，10个百分点对应1回合；这些是已观察到的配对变化，不据此推断每个任务的稳定增益或失败机制。
