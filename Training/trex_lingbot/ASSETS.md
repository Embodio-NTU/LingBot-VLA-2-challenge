# 资产位置（2026-10-24 核验快照）

大资产只留在授权的计算节点/共享盘；Git提交代码、模板、来源哈希和验证报告，不提交原始数据、权重、checkpoint、录像或本机配置。

|资产|位置与状态|
|---|---|
|本分支代码主副本|RBS-PC：~/Projects/LingBotVLA-Deployment-pick-and-plug，分支Deployment-pick-and-plug|
|原共享工作区|RBS-PC：~/Projects/LingBotVLA；保留其他任务未提交改动，不因本次整理切换其分支|
|Drive源包|jiarui-gdrive:dexupload/tube1009/tube1009_trex_all1234_converted_20261023/tube1009_trex_all1234_converted.tar|
|原始分块（实际存在）|B4 /mnt4/cyh/lingbot_trex_rgb_20261023_staged/chunks/chunk_NNNN.bin；完整81块，未到齐时不能正式转换|
|单块校验|同根manifests/chunk_NNNN.sha256；来源完整包哈希见archive_manifest.json|
|下载后台服务|RBS-PC systemd --user：lingbot-trex-transfer-20261024.service；日志在原仓库Operations/trex-transfer-20261024/transfer.log|
|下载状态|共享根transfer_20261024/progress_NNNN.json；完成后archive_verified.json记录完整包校验|
|内存缓冲|B4 /dev/shm临时文件，每流最多512MiB；节点内tmpfs，不是跨节点共享目录|
|跨节点共享存储|/mnt4是Ceph；已核验B4和B6可见，其他节点须重新检查|
|已提取前缀（实际存在）|共享根extracted_partial/；只有前缀，不能当完整归档|
|旧pilot数据|/mnt/cyh/lingbot_trex_rgb_20261023_staged_pilot/lerobot_partial，train624/val70，仅一个demo|
|正式extracted（计划，尚未生成）|/mnt4/cyh/lingbot_trex_rgb_20261024_formal/extracted|
|正式LeRobot（计划，尚未生成）|/mnt4/cyh/lingbot_trex_rgb_20261024_formal/lerobot，包含train/、val/、norm_stats.json、dataset_manifest.json|
|官方6B权重|B6可见/media/home/chenyuhong/lingbot/models/lingbot-vla-v2-6b|
|tokenizer|/media/home/chenyuhong/lingbot/models/Qwen3-VL-4B-Instruct-config|
|MoGe|/media/home/chenyuhong/lingbot/models/MoGe-2-vitb-normal/model.pt|
|训练环境|/media/home/chenyuhong/lingbot/envs/lingbotvla；Python3.12 / torch2.8.0+cu128|
|既有短训与恢复产物|B6 /mnt4/cyh/lingbot_trex_debug_20261024/|
|完整step2恢复源|该目录continuous/checkpoints/global_step_2|
|连续step4对照|该目录continuous/checkpoints/global_step_4|
|最终修复后的恢复step4|该目录resumed_rng_fixed/checkpoints/global_step_4|
|正式训练输出（计划，尚未启动）|/mnt4/cyh/lingbot_trex_train_20261024_0to4000/output/|

数据转换预期：84290行；训练77373、验证6917，原始source demo级隔离。转换结果以实际manifest为准，不从期望数量宣称已完成。
原始提示词含多种试管操作；保持来源文本，不将所有行伪装成同一task。

## 查询

通过RBS-PC使用已有SSH别名；先ssh -G核对endpoint，再核对目标hostname/账号。

```bash
systemctl --user status lingbot-trex-transfer-20261024.service
# 在B4/B6，只检查已知项目目录，不扫描整个共享挂载。
ls /mnt4/cyh/lingbot_trex_rgb_20261023_staged/chunks/chunk_*.bin
cat /mnt4/cyh/lingbot_trex_rgb_20261023_staged/transfer_20261024/progress_*.json
```

B6优先（lyg2112，chenyuhong，8×A10080GB）；pub-12、a7为备选。空闲状态和目录可见性不保证持续，启动前重新核验；不停止他人任务。
