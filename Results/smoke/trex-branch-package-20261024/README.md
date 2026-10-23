# 分支原生打包验证：2026-10-24

分支：Deployment-pick-and-plug，基于03b7cb7。使用独立worktree，仅纳入试管相关资产；原feature/input-perturbation工作区保持原分支及未提交改动。

## 检查结果

- 7项CPU回归通过：同源demo片段隔离、padding排除/非有限值拒绝、全padding拒绝、归档哈希/流式解包/输出保护、tar目录逃逸保护、已有run目录拒绝、loader与strict DCP补丁装配。
- Bash启动脚本语法检查通过，Python入口语法检查通过。
- B6/lyg2112上直接运行本分支的`Training/trex_lingbot/launch.sh`，从官方权重训练2步并保存完整DCP。
- 从该step2 DCP启动新目录，完成step3–4及最终DCP保存。
- 通过本分支`verify_resume.py`与先前连续0→4对照：8 rank首批完整batch和CUDA RNG指纹精确一致，逐步loss/辅助loss/梯度/LR差为0，最终所有rank的数据位置/scheduler/四种RNG/history一致。
- 验证未启动正式4000步，未使用不完整归档作为正式数据，B6 GPU在短测正常退出后释放。

## 独立运行装配中解决的问题

- 原始loader的预计算16×31动作通过独立patch接入，不修改保留上游的vendor目录。
- 统一训练入口仅在history_sidecars/task_weights启用时套用HistoryDataset，避免普通T-Rex数据依赖历史增强getdata接口。
- 显式保存/恢复data_epoch和data_epoch_step，保护mid-epoch迭代器创建时的Torch CPU RNG。

验证运行根：B6 `/mnt4/cyh/lingbot_trex_branch_validation_20261024/`。
- smoke-v3：本分支从零起训2步；output/checkpoints/global_step_2为完整恢复源。
- resumed：本分支step2→4；output/checkpoints/global_step_4为恢复产物。
- verification.json：与此前连续对照的验证结果。
失败装配目录smoke、smoke-v2及日志保留，未覆盖或删除。

此前模型和优化器全量tensor精确一致的检查见[初始烟测报告](../trex-rgb-20261024/README.md)。本次打包验证比较严格加载证据、数值、输入和最终extra_state，不重复声称对本次新DCP逐元素扫描全部tensor。

本次使用旧pilot，不能据此报告验证集性能或真机成功率。正式数据仍需完整下载、校验、source-demo级拆分和转换。
