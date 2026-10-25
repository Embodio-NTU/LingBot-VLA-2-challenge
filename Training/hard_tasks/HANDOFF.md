# V6 9500 → 高难专项 11500 接替说明

本阶段只准备好数据索引、配置和采样实现，**尚未启动，也未部署自动接替服务**。等待当前V6增强阶段完成，再由下游agent选择空闲8卡A100和足够磁盘启动。

## 已确定配置

- `Training/configs/finetune_hard_p1p2_v6.yaml`：9500→11500，共2000步；保存10000/10500/11000/11500完整DCP。
- 48任务、2400 clean episodes、523440帧；P1 35任务、P2 13任务；每任务基础权重4:1，层预算91.5033%/8.4967%。完整规则及CSV见 `Training/data/hard_p1p2_v6/README.md`。
- 外层按样本50%完全clean、50%进入增强分支；分支内V6/A/B/C独立按70%/70%/70%/30%触发，总样本边际概率为35%/35%/35%/15%。参数位于`data.aug.mixture`；`sample_p=1`避免二次门控。四项全不触发仍允许，故至少50.945%的样本没有启用任何扰动。概率是期望值，不强制每个batch一半。
- A：归一化关节σ=0.03，夹爪高斯σ=0；A启用后25%概率将整体状态替换为可学习空状态（包括夹爪有效维度，padding为零），其余75%使用关节噪声。空状态总边际概率8.75%。原动作标签不改。
- B：每个样本随机遮挡10–30%视觉patch，以可学习向量替换；主嵌入及全部DeepStack共享patch掩码，不改变序列长度、mRoPE位置或attention mask。
- C：每个token按自身RMS乘以均匀采样的5–10%作为高斯σ，对主嵌入及DeepStack加噪；C先于B，B掩码位置最终使用可学习常量。
- V6内部概率不变，regular_noise条件概率0.3，总边际概率10.5%。当前/未来帧和三个相机共享V6开关；teacher约定不变。clean分支不替换指令、不变换图像、不做A/B/C，`image_augment=false`。同一frame/epoch沿用确定性分支及触发组合；A/B/C具体噪声由已保存Torch RNG控制。推理eval关闭全部扰动。
- 8GPU、BF16、Muon、compile、seed42，mbs16/accum8/global1024；原cosine horizon50000，未重启学习率周期。
- 首次阶段切换：严格恢复原model/optimizer/scheduler/已保存RNG，仅初始化新增可学习空状态/视觉掩码向量及其优化器状态（`initialize_input_perturbation=true`），**有意重置dataloader到epoch0/step0**，global_step保留9500。不能将50任务旧游标带入新加权流。

## 源checkpoint与磁盘

当前V6训练位于B4（lyg2103）：

```text
/var/tmp/chenyuhong/lingbot-v6-8000-9500-20261021/run/output/checkpoints/global_step_9500
```

这是**预定源路径**，本次准备时尚未核验9500已保存，不能从计划认定存在。先确认当前service训练到9500并退出，检查model/optimizer metadata、metadata引用的所有分片以及8个extra_state。不要用历史V2b或hard_p1 checkpoint代替。

用下列只读检查核验step9500、scheduler horizon、所有已保存RNG和输出磁盘。一个DCP约49GiB，本阶段四份；保留训练入口的200GiB保存保护。建议起始可用空间至少约410GiB（脚本按实测checkpoint大小计算）。

用户已明确授权空间不足时使用 `/mnt/cyh` 或 `/mnt4/cyh`。2026-10-21在B4的只读检查中，两者可写，可用空间分别约1.5T和3.7T。优先选择全新目录 `/mnt4/cyh/lingbot-hard-p1p2-v6-9500-11500-20261021`，备选 `/mnt/cyh/lingbot-hard-p1p2-v6-9500-11500-20261021`；本次准备未创建这些训练目录。启动时重新检查目标节点挂载、可写性和实时空间，并确认run目录不存在；若已存在，另取新名称。代码与cache可保留在个人本机目录。挂载提供的是磁盘容量，不增加RAM或显存。不删除旧产物，不修改他人文件，不扫描共享盘。

```bash
python Training/hard_tasks/preflight.py \
  --checkpoint /actual/path/global_step_9500 \
  --output-parent /mnt4/cyh
```

## 首次启动

按AGENTS.md重新核查SSH路径、hostname、8卡空闲和账号/目录归属。同步本次代码，特别是 `Training/prepare.py`、`Training/train.py`、`Training/hard_tasks/`、新配置、`Training/data/hard_p1p2_v6/`、完整`Training/input_perturbation/`、`Augmentation/integration.patch` 和包含 `sample_enabled` 的增强模块。仅复制YAML不够：上游默认均匀帧采样不会执行权重，旧接入代码也不会把共享分支传入模型。

使用现有独立训练环境。paths.env从`Training/paths.env.example`创建，RESUME_CHECKPOINT指定核验过的V6 9500完整DCP；clean/model/tokenizer/MoGe路径必须在目标主机可读。无需干扰物库。选择全新run目录：

```bash
export LINGBOT_PATHS_FILE=/absolute/local/paths.env
bash Training/launch.sh --profile finetune_hard_p1p2_v6 \
  --run-dir /mnt4/cyh/lingbot-hard-p1p2-v6-9500-11500-20261021
```

prepare默认使用本集合，复制manifest进入run，验证真实LeRobot帧区间/episode数及指令哈希，安装有状态加权采样器和V6。运行provenance包含manifest和增强源码哈希。`RESUME_CHECKPOINT`若不存在会直接拒绝，不回退至旧权重。

首次迁移检查日志 `INPUT_PERTURBATION_INITIALIZED`、`STRICT_RESUME_LR_VERIFIED`、`STRICT_RESUME_RNG_VERIFIED`、`FINETUNE_DATALOADER_RESET`、`STRICT_RESUME_BATCH_VERIFIED step=9501`，以及后续实际step/loss。新checkpoint保存`data_epoch`/`data_epoch_step`，与global_step分开，避免阶段切换后的恢复错位。

## 本阶段中途断点恢复

从本阶段10000/10500/11000恢复时，保持同一manifest、训练参数、8rank和seed。paths.env切换到对应完整DCP，选择新run目录，并显式恢复加权dataloader；不要再次重置：

```bash
bash Training/launch.sh --profile finetune_hard_p1p2_v6 \
  --resume-step 10000 --resume-dataloader \
  --run-dir /absolute/new/hard-p1p2-v6-resume10000
```

prepare对9500首次切换启用一次性新增向量迁移；对后续`--resume-dataloader`自动设置`initialize_input_perturbation=false`，严格恢复新增参数及其动量，同时校验保存的mixture/扰动配置。后续不要再传`--initialize-input-perturbation`。

9500初始切换不允许`--resume-dataloader`；后续步数不允许无此标记继续。目标仍11500，不能把max_steps改为学习率周期。

## 已完成验证及边界

此前仅V6 50%门控版本在B4已有Python3.12/PyTorch2.8+cu128环境，禁用CUDA进行了CPU验证（下述门控比例是旧版证据）：5项加权采样/恢复/语义测试+5项V6测试全部通过；含真实StatefulDataLoader双worker预取后的精确恢复。实际prepare组装成功，48任务/2400episode的真实帧区间和来源检查通过。实际patched VLADataset在10000样本中启用5115次；rank0抽样65430帧，P1占比0.914122，接近目标0.915033。

运维证据在 `Operations/hard-p1p2-v6-20261021/`。远端CPU检查目录 `/var/tmp/chenyuhong/lingbot-hard-p1p2-config-check-20261021/prepare-only` 仅用于组装，借用了现存8k路径做存在性检查，**不可作为正式run或9500已存在的证据**。没有加载checkpoint、执行GPU试训或改动正在跑的V6服务。正式启动前仍需验证9500 DCP；不能将CPU测试称作正式训练成功。

新版共享门控在B4的Python3.12/PyTorch2.8环境通过32项CPU测试及实际prepare验证，见 `Results/smoke/hard-p1p2-mixture-20261021/README.md`、`Operations/hard-p1p2-v6-20261021/mixture-validation.log`。10000样本观测增强分支49.46%、V6/A/B/C分别34.19%/34.82%/34.66%/14.98%。9500首次迁移及10000严格恢复配置均组装通过。检查目录 `/var/tmp/chenyuhong/lingbot-hard-mixture-check-20261021-9I7iEh` 同样借用了8k路径，只用于组装，不能用于正式训练。新版替代旧的V6 50%概率配置；尚未做真实6B模型8卡FSDP2迁移或GPU训练验证。

语义标签是clean seen文本启发式提取，未声称视觉标注准确率；其影响有界。比赛规则解释沿用`Competition/Rules/v6-augmentation-decision.md`，不是主办方认证。
