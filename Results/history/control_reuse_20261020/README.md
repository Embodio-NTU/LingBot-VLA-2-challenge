# 复用既有 baseline10k 对照

按最新用户指示，C/D 的 control10k 改用既有 baseline 10k，停止本轮重复对照。历史组训练持续且参数未变。本报告只记录切换证据，不是阶段B最终报告或成功率结论。

- 源 checkpoint：`/mnt/cyh/lingbot_vla2_resume9000_20261017_123458/run/checkpoints/global_step_10000`。
- 128 model + 128 optimizer 分片、metadata、8 rank extra_state，52,645,004,457 bytes；全rank global_step/scheduler=10000。模型配置与本轮相同，clean清单及原state normalization SHA一致，见 [来源核验](checkpoint_lineage_audit.json)。严格推理导出校验另行保存。
- 本轮新对照停止于9710，已发生1710个新增更新；[停止证据](stopped_control.json)。所有9k checkpoint、日志和消耗保留，不作为最终对照模型。
- [原事件来源](provenance.json)包含两份TensorBoard SHA；导入8001–10000全部2000步真实float32标量，未使用文本舍入、插值或新对照补值。完整性、重复和非有限检查通过。
- [17个窗口](loss_windows_9700.json)历史/旧对照loss比0.9473–0.9785，无发散触发。该差异不用于判断策略效果。
- [曲线快照](training_snapshot/README.md)区分旧对照与新历史，历史9725仍在训练；不是最终训练状态。

旧对照在9k重启、仅保存Torch CPU RNG。没有证明与本轮历史组的batch顺序、CUDA/Python/NumPy随机状态逐步一致；因此不是严格随机配对续训。推理保持相同BF16、vision FA2/action eager、fixed-order MoE、H50/flow10、k、观测/录像、无平滑、冻结seed与成功判定。效果仍按同场景seed配对评估。

远端control_reuse目录内loss_windows_initial.json采于适配状态切换前，其中控制值实际来自停止的新对照；audit_note.txt明确标记，原文件保留。本地只归档带明确旧事件provenance的确认版本，避免混用。
