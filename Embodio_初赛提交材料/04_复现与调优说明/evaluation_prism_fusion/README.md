# 融合 V3 step500 评测归档

50任务×clean/randomized×10个有效回合，共1000回合。clean462/500（92.4%）、randomized346/500（69.2%），总体808/1000（80.8%）。全部100个单元完成，无待审查运行错误。该预算区别于官方每单元100回合的10000回合预算。

`episodes.csv`保存各任务/setting/seed的实际结果；`summary.json`保存分母和成功数；`provenance.json`保存源report/ledger校验摘要、checkpoint摘要、推理参数及405→500训练链路。归档每单元按seed升序取前10个已接受回合，与源report一致，选择不依赖成功或失败。`checksums.json`固定本归档和对应结果文件。

在任意目录执行 `python3 verify_results.py`（此文件所在目录），即可核对模板字段、50任务、每单元10个不重复seed及全部成功数。原始ledger中运行期间产生的路径与机器信息不进入公开归档。

本轮加载H32/k24/flow10、当前仿真GT深度、原生混合精度的融合模型；没有把独立D16250结果并入融合成绩。融合checkpoint整合与VERIFIED.json单独补充，不以此统计校验代替权重核验。
