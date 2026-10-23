# T-Rex RGB/state/action：8卡短训与完整恢复验证

结论：B6（lyg2112，8×A100-SXM4-80GB）通过短程训练、完整DCP保存和严格恢复验证。GPU已在训练正常退出后释放。

|项目|结果|
|---|---|
|基础NCCL|8 rank各40次all-reduce/all-gather，数值一致|
|连续训练|step1–4完成，loss/gradient有限；无额外排障CUDA同步|
|保存|step2/4完整DCP，model/optimizer各有.metadata及8份extra_state|
|恢复|从step2恢复到新目录，完成step3–4并保存|
|首批数据|8 rank完整batch和CUDA RNG指纹均精确一致|
|恢复数值|step3/4 loss、VLA loss、grad norm、LR绝对差均为0|
|最终模型|13412个tensor chunk全量逐元素精确一致|
|最终优化器|19973个tensor chunk及33个非tensor状态全量精确一致|
|最终extra_state|8 rank的step、数据游标、scheduler、dataloader、CPU/CUDA/Python/NumPy RNG、history全部一致|

## 修复

- `Training/train.py`的checkpoint保存/恢复访问`data.aug`时允许属性缺失。此前试管无增强配置可训练，但保存时因此退出。
- mid-epoch恢复重建StatefulDataLoader迭代器会额外消耗Torch CPU RNG。使用`torch.random.fork_rng(devices=[])`保护该恢复时的迭代器创建。首次恢复的模型/优化器已精确匹配，但最终CPU RNG偏移；修复后再独立恢复，完整随机状态也一致。
- 运行源码应用已有`Training/checkpoint.patch`，严格恢复optimizer，禁止静默跳过。

两处入口修复已同步RBS-PC版本控制工作区。`Operations/trex-debug-20261024/fixes-only.patch`单独记录本次改动，保留用户原有未提交更改。

## 固定配置与边界

官方lingbot-vla-v2-6b完整初始化，保留current/future depth/video alignment，无触觉。PyTorch2.8.0+cu128、CUDA12.8；8卡FSDP2、BF16、Muon、seed42、mbs1/global batch8、chunk16×31、padding55D。
use_compile=false、rmpad=false、num_workers=0；OMP/MKL/OpenBLAS线程各1，独立缓存目录。constant LR5e-5，专家LR1.414213562373095e-4；scheduler horizon50000。
未延长或禁用NCCL watchdog，未删除alignment head或跳过optimizer恢复。

原a6 watchdog卡死未在B6复现，尚不能定位a6原始根因。本次证明B6上述配置可完成短训和严格恢复，不代表长训稳定性或真机成功率。
pilot的624/70帧来自同一个demo，仅用于链路测试。正式train/val须按experiment_split.json重建并计算训练集统计。

## 运行与证据

计算节点根：`/mnt4/cyh/lingbot_trex_debug_20261024`。
- `continuous.yaml` / `train_validated.sh`：0→4，在2/4保存。
- `resumed_rng_fixed.yaml` / `train_rng_fixed.sh`：最终修复版step2→4。
- `continuous/checkpoints/global_step_2`：完整恢复源。
- `continuous/checkpoints/global_step_4`：连续运行对照。
- `resumed_rng_fixed/checkpoints/global_step_4`：最终恢复结果。
- `validation_rng_fixed.json`、`checkpoint_comparison_rng_fixed.json`、`extra_state_comparison_rng_fixed.json`：最终逐项结果。

配置、源码快照、运行脚本、日志和JSON报告已同步RBS-PC的`Operations/trex-debug-20261024/`。大checkpoint留在计算节点，不搬到RBS-PC或提交Git。所有旧试跑和数据保留。

后台数据传输服务`lingbot-trex-transfer-20261024.service`独立继续。已修复B4系统Python不支持hashlib.file_digest的问题，chunk9及后续实际完成并校验；经/dev/shm缓冲写入/mnt4/cyh共享目录。
