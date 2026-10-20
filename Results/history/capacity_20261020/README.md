# 跨节点评测容量验收

2026-10-20 01:44 UTC。B8/lyg2121、a4/lyg2108各使用GPU0/1执行固定r004的click_bell clean/randomized seed0；原8k权重、BF16 vision FA2/action eager、fixed-order MoE、k35/H50/flow10与a7主基线相同。四回合均valid且场景核验通过，详见[原始结果](smoke.json)。它们是容量烟测，不并入C/D或原8k主结果。

首次尝试四回合均因NVRTC临时目录路径过长在初始化失败，原invalid_env及failure_stage=initialization保留。worker改用短的独立/tmp目录，未改官方执行器、环境包或编译选项，新目录重跑同一四回合通过。两次目录分别为共享运行根下`evaluation/capacity_20261020T013500Z`与`evaluation/capacity_20261020T014100Z`。

| 设置 | 每节点推理次数 | 执行动作数 | 与a7对应回合完整预测动作最大绝对差 | flow噪声hash/场景hash |
| --- | ---: | ---: | ---: | --- |
| clean | 2 | 65 | 0（B8与a4） | 均一致 |
| randomized | 3 | 73 | 0（B8与a4） | 均一致 |

编排器在尚未开始C的waiting_B状态平移到新不可变部署204e83d；旧状态/日志保留，仅终止本路线旧协调器本身，训练与评测worker未中断。未来历史组B6+B8共16卡、对照B7+a4共15卡（a4 GPU4有其他进程，排除）；每worker仍先核验物理GPU空闲，冲突时等待。新资源只影响墙钟时间，960个C回合及2000个D回合的任务/seed/协议完全不变。已通过模拟计划逐项一致性与GPU冲突验收；正式启动前继续查资源协调文件。

05:35 UTC新增B4/lyg2103：两回合完整动作/flow噪声/场景/执行步数均与B8/a4逐项一致，见[B4验收](B4_verified.json)。未来历史评测使用B6+B8+B4，24卡；活动对照C仍B7+a4，15卡。B1也已通过[B1验收](B1_verified.json)，固定原8k补测使用其GPU7，GPU1–6等待RTC当前队列释放。所有增加只改变分配，不改变冻结任务/seed/成功规则。
