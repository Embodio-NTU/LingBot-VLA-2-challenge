# k37 复核字体发现故障与完整重跑

旧尝试 `/var/tmp/chenyuhong/rtc-20261020T020015Z-review` 的 21 个在途 episode 曾同时阻塞于 `fc-list` 的 NFS 访问。02:23 UTC 向本任务三个 run 写入 STOP，worker 按原 1800 秒超时和进程组清理退出。没有杀未知任务或处理 GPU0。NFS 在退出期间恢复，部分回合完成，因此最终计数不同于最初停滞快照。

最终 49/480 有结果：36 valid、13 runtime_error、431 未执行；13 个错误均为 `Episode process failed/timeout: returncode=-15`。这 49 回合不纳入后续选 k 或成功率比较，原结果保留，不拼接幸存回合。未达到每组 200 回合，不套用正式 2% 异常率触发统计；基础设施故障已独立处置。

旧尝试 episode 墙钟时间合计 11.533034 GPUh，含等待字体的时间；不是纯推理时间，也未含启动和服务空闲的完整占卡成本。此额外成本与重跑成本分别披露。

修复仅在新私有目录设置 FONTCONFIG_FILE 与 MPLCONFIGDIR，以本机 /usr/share/fonts 和私有缓存隔离共享字体目录，不改观测、官方执行器或成功判定。B1/a1/a3 CPU 字体发现与 matplotlib 检查通过，恢复/选择/收集回归 7 项通过。

02:42 UTC 三节点旧 worker 全部退出、GPU1–7 空闲后，唯一恢复控制器派发 `/var/tmp/chenyuhong/rtc-20261020T024205Z-review-fontfix1`，完整重跑冻结的 480 回合。jobs SHA256 `436ca5118cdc76e4ac1cdd41d0ff9b91d10bd305a0ad847c6bd47a4468aae36c`。首次复核 9 valid、0 runtime_error，全部保持原场景验证；这是恢复证据，不是最终阶段结果。

资源仅 B1/a1/a3 GPU1–7；B6/B7 禁用，历史路线资源不动。完整旧导出、修复 CPU 探针、重跑派发元信息和哈希随本报告归档。
