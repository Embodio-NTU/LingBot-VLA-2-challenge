# 16000 checkpoint：100 回合评测归档

团队 Embodio，team_id `1385359`，模型 `paired_control_16000`。2026-10-26 收集并核验了 50 tasks × {clean, randomized} × 100 个有效回合。以逐回合记录重新汇总，不以监控进度代替成功数。

| 设置 | 成功数 / 有效回合 | 成功率 |
|---|---:|---:|
| Clean | 4407 / 5000 | 88.14% |
| Randomized | 2418 / 5000 | 48.36% |
| 总计 | 6825 / 10000 | 68.25% |

## 官方 JSON 格式

`../../01_评测结果/results.json` 严格沿用官方 JSON 模板：`schema_version: 1`、`team_id`、`results.clean/randomized.<task>.attempts/successes`。所有 100 个单元的 `attempts` 均为 100。原始 JSON 模板保存在 `official_results_template.json`，模板/ZIP SHA-256 见 `provenance.json`。未添加主办方模板之外的字段。格式核验不代表平台已接收或主办方已认可评测流程。

## 统计口径

`attempts: 100` 表示每个 task/setting 单元纳入提交汇总的有效策略回合数；策略失败保留在分母内，无效环境和运行错误单独归档且不计入有效回合。`task, setting, seed` 唯一性、逐任务分母、服务 metadata 和权重校验均由 `verify_results.py` 离线核对。

## 模型与推理一致性

所有收集节点的导出校验收据均指向 global step 16000，1708 个张量精确匹配，7 个权重分片 SHA-256 一致；同时与同一 checkpoint lineage 的权重分片审计一致。导出校验收据保存在 `provenance.json`，Git 不含权重实体。

推理：combined，k=35，H=50，flow steps=10，BF16，vision FlashAttention2，beta=10、alpha=1、d=0，policy seed=0，无历史编码器；模型归一化 SHA-256 一致。实际服务源码哈希、各节点硬件和导出证明均按 metadata_id 保留，未把不同代码快照合并成同一源码哈希。

平台、GPU 型号与数量、系统/驱动、PyTorch、运动规划器和 Dockerfile 说明见 [评测环境披露](../evaluation_environment.md)。

## 归档文件与复核

- `episodes.csv`：10000 个有效回合，保留 seed、成功标记、匿名来源 ID、原始记录哈希、metadata_id 与场景核验字段。
- `tasks.csv`：100 个任务/设置单元的分母、成功数及成功率。
- `summary.json`：团队内部汇总及审计摘要，不是官方提交 schema。
- `attempt_audit.json`：留存筛选/运行错误及该 seed 是否有有效结果，路径字段使用包内相对标识。
- `provenance.json`：来源、收集时间、模板哈希、服务 metadata、导出核验收据和完成记录。
- `checksums.json`：相对提交目录的内容哈希。

在任意位置执行 `python3 verify_results.py`（使用脚本实际路径）即可离线核对官方格式、所有单元计数、逐回合唯一性、导出收据和归档哈希。此检查不重新运行仿真，也不读取或重新计算远端模型权重。
