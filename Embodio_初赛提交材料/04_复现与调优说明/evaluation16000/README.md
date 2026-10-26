# 16000 checkpoint：100 回合评测归档

团队 Embodio，team_id `1385359`，模型 `paired_control_16000`。2026-10-26 收集并核验了 50 tasks × {clean, randomized} × 100 个有效回合。以逐回合记录重新汇总，不以监控进度代替成功数。

| 设置 | 成功数 / 有效回合 | 成功率 |
|---|---:|---:|
| Clean | 4407 / 5000 | 88.14% |
| Randomized | 2418 / 5000 | 48.36% |
| 总计 | 6825 / 10000 | 68.25% |

## 官方 JSON 格式

`../../01_评测结果/results.json` 严格沿用用户从 ROG Windows 提供的 `必读_模板和目录要求 (1).zip` 内 JSON 模板：`schema_version: 1`、`team_id`、`results.clean/randomized.<task>.attempts/successes`。所有 100 个单元的 `attempts` 均为 100。原始 JSON 模板保存在 `official_results_template.json`，模板/ZIP SHA-256 见 `provenance.json`。未添加主办方模板之外的字段。格式核验不代表平台已接收或主办方已认可评测流程。

## 回合构成和口径

- 每个任务/设置沿用此前 10 个有效回合，再补 90 个有效回合；共 1000 + 9000 = 10000。`task, setting, seed` 无重复，无缺失单元。
- 前 1000 条使用冻结的专家可行场景及配对场景核验；新增 9000 条在线进行专家可行性筛选。两阶段不能描述为一次全新、完全相同场景校验流程的评测；新增记录的 `paired_scene_verified` 为 false。
- 已完成的策略失败也保留在分母内。无效环境与运行错误不混入有效回合；错误记录单独保留。
- 新增阶段留存 7221 个 `invalid_env` 文件、592 个 `runtime_error` 文件。后者中 564 个文件对应的 task/setting/seed 最终有有效结果，28 个没有。错误包括启动阶段 executed-count 检查失败及后续连接关闭；未将运行错误伪装为策略成功或失败。
- 上述是新增阶段现存错误文件数，不等于所有历史尝试的精确次数：重试可能覆盖同名错误文件，且不含此前 1000 条的全部历史尝试。`attempts: 100` 是本次提交所汇总的有效策略回合数，不是包括筛选和错误在内的调用次数。

## 模型与推理一致性

所有收集节点的导出校验收据均指向 global step 16000，1708 个张量精确匹配，7 个权重分片 SHA-256 一致；同时与此前复用结果的权重分片审计一致。完整原始路径和导出校验收据保存在 `provenance.json`，Git 不含权重实体。

推理：combined，k=35，H=50，flow steps=10，BF16，vision FlashAttention2，beta=10、alpha=1、d=0，policy seed=0，无历史编码器；模型归一化 SHA-256 一致。实际服务源码哈希、各节点硬件和导出证明均按 metadata_id 保留，未把不同代码快照合并成同一源码哈希。

## 归档文件与复核

- `episodes.csv`：10000 个有效回合，保留 seed、成功标记、来源节点/路径、原始记录哈希、metadata_id 与场景核验字段。旧 1000 条的记录哈希为源 JSON 条目的规范化哈希；新增条目为原始单回合文件字节哈希。
- `tasks.csv`：100 个任务/设置单元的分母、成功数及成功率。
- `summary.json`：团队内部汇总及审计摘要，不是官方提交 schema。
- `attempt_audit.json`：新增阶段留存的筛选/运行错误及该 seed 是否有有效结果。
- `provenance.json`：来源、收集时间、模板哈希、服务 metadata、导出核验收据和完成记录。
- `checksums.json`：相对提交目录的内容哈希。

在任意位置执行 `python3 verify_results.py`（使用脚本实际路径）即可离线核对官方格式、所有单元计数、逐回合唯一性、导出收据和归档哈希。此检查不重新运行仿真，也不读取或重新计算远端模型权重。
