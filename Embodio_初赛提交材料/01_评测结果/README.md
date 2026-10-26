# 两套独立结果

| 实现 | 官方字段格式文件 | 预算 | 总体 |
| --- | --- | --- | --- |
| PrismLingBot（默认） | `results.json`，同份归档 `prism_fusion/results.json` | 每任务/setting10，共1000 | 808/1000（80.8%） |
| 独立LingBot D16250（fallback） | `lingbot_d16250/results.json` | 每任务/setting100，共10000 | 6788/10000（67.88%） |

顶层默认对应PrismLingBot（V2 adapter融合405步 → V3策略微调500步），执行`bash eval.sh`即可选择。若赛方不接受融合，请采用D16250 fallback的独立JSON、checkpoint及`bash eval.sh --variant lingbot_d16250`入口。两个JSON都保留官方schema_version/team_id/results字段和50个任务，不添加自定义方案字段，不把1000回合改写为10000，不混用两套结果与权重。
