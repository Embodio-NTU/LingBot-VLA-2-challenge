# 路径重构与训练烟测

在 B2（lyg2052，8×A100 80GB）使用本次重构代码和真实 clean 数据完成以下短程测试。所有测试保持 global batch 1024、BF16、Muon、compile 和 50000 步学习率周期；仅缩短停止步数。

| 链路 | 实际更新 | 单卡 batch × 累积 | 结果 |
| --- | --- | --- | --- |
| V2b 从历史 8k 恢复 | 8000 → 8002 | 16 × 8 | 训练、保存通过 |
| V2b 从新 checkpoint 恢复 | 8002 → 8003 | 16 × 8 | 完整恢复、训练、再保存通过 |
| baseline 从官方基座启动 | 0 → 1 | 4 × 32 | 训练、保存通过 |
| baseline 切换 batch 配置 | 1 → 2 | 4 × 32 → 16 × 8 | 完整恢复、训练、再保存通过 |
| baseline 从历史 9k 恢复 | 9000 → 9001 | 16 × 8 | 完整恢复、训练、保存通过 |

每次保存均检查 128 个 model shards、128 个 optimizer shards、两份 `.metadata` 和 8 个 rank 的 extra_state。恢复校验包括步数、优化器、scheduler/LR、dataloader 状态和首批 batch；训练日志的 loss 与梯度均为有限值，五个训练服务正常退出。

新 checkpoint 保存并恢复 Torch CPU/CUDA、Python、NumPy 四类 RNG 状态。历史 8k/9k 只保存了 Torch CPU RNG，入口会明确记录这一限制，不能补回历史未保存的状态。

CPU 和资产检查覆盖 26 项增强回归、50 任务/2500 clean episode 映射、真实 HDF5 三相机增强与长短键逐像素一致、真实 MP4 解码、500 个干扰物哈希，以及已有输出目录/无效恢复路径/无效停止步数的拒绝逻辑。官方 358 文件源码保持原样；70 个训练、增强和数据索引文件的本地与远端 SHA256 一致。

证据：[verification.json](verification.json)、[cpu-verification.json](cpu-verification.json)、[runtime-source-hashes.json](runtime-source-hashes.json)。完整日志与运行 provenance 归档在 Git 忽略的 `Operations/path-smoke-20261020/`，大 checkpoint 留在 B2 本地测试目录 `/var/tmp/chenyuhong/lingbot-path-smoke-20261020/`。

本轮修复了路径耦合、配置解析中的 null/空列表问题、优化器恢复异常被静默跳过的问题，并补齐新 checkpoint 的 RNG 状态。试跑还发现保存接口误传 `weights_only`，修复后重新执行上述测试；失败试跑产物保留。compile 有 graph break/recompile 告警，未阻止训练和保存。

这是短程训练/保存/恢复验证，没有重跑完整 10k/16k 训练或官方策略评测，也没有重新预处理全量数据、计算归一化或生成全部干扰物库。V2b 继续保留 `NOT_FOR_SUBMISSION` 标记。既有 B4 正式训练、共享环境和原始训练产物未修改。
