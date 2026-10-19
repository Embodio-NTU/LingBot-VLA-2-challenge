# RoboTwin2.0 指定 clean 训练集

官方来源：[TianxingChen/RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)。本项目固定 revision `3dc3b798668feb99ac61cc9086d84cbcc3d79186`。

仅选择 `dataset/<task>/aloha-agilex_clean_50.zip`，共 **50 个任务 × 50 条 = 2500 episodes**。50 ZIP 总大小 **23,780,715,316 bytes**（约 22.15 GiB）。本目录包含资源索引，不包含 ZIP、HDF5、视频或 LeRobot 实体数据。

| 文件 | 含义 |
| --- | --- |
| [clean_archives.manifest.json](clean_archives.manifest.json) | 本项目生成的官方 archive 索引：task、路径、大小、SHA256、期望 episode 数 |
| [tasks.txt](tasks.txt) | 由 archive 索引生成的 50 个任务名称，无机器绝对路径 |
| [Provenance/clean_episodes.manifest.json](Provenance/clean_episodes.manifest.json) | reference 既有的历史逐 episode 与指令哈希，共 2500 条；属于本地处理溯源记录 |

本次已将 50 个 archive 的大小与 LFS SHA256 对照公开 HF API，全部一致；未重新下载数据验证内容。archive 清单的历史 `REMOTE_ARCHIVES_ONLY_EPISODES_NOT_YET_VERIFIED` 状态原样保留；episode 清单的 `complete_2500: true` 属于后来历史记录，不证明本地现存数据或当前远端状态。

episode 清单中的路径相对于原项目数据根，包含历史 `seen` 指令处理信息，不能作为本机可直接读取的训练路径。reference 的早期 `clean_release_episodes.manifest.json` 未覆盖全部任务，本次未把它当作完整数据索引。

实际训练前应完成 clean 解压/转换、只读 seen 指令、建立本机训练列表并用该 clean 集计算归一化统计。上游混合训练列表及预计算统计见 [Code 说明](../Code/README.md)，不能直接套用。历史本机路径列表与自定义归一化配置保留在 reference，后续整理项目训练流程时再抽取。
