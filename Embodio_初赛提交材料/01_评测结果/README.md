# 两套独立结果

| 实现 | 官方字段格式文件 | 预算 | 总体 |
| --- | --- | --- | --- |
| 独立LingBot D16250 | `results.json`，同份归档 `lingbot_d16250/results.json` | 每任务/setting100，共10000 | 6788/10000（67.88%） |
| LingBot + PrismWAM-Star | `prism_fusion/results.json` | 每任务/setting10，共1000 | 808/1000（80.8%） |

顶层默认对应D16250。融合方案由赛方决定是否采用；选用融合时请使用其独立JSON及`--variant prism_fusion`入口，不与默认D16250权重或结果混用。两个JSON都保留官方schema_version/team_id/results字段和50个任务，不添加自定义方案字段，不把1000回合改写为10000。
