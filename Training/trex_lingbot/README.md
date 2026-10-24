# UR5e + Sharpa：试管 RGB/state/action 微调

本分支用于试管 pick-and-plug 真机 demo，从官方 LingBot VLA 2 6B 初始化。
不接触觉，不作为 RoboTwin clean-only 仿真赛道训练。训练链路已在 B6 做过短训和完整恢复；真机控制桥接尚未实现。

## 数据与动作契约

- 输入：两路 RGB（slow/head→camera_top，fast/wrist_right→camera_wrist_right）、31D state、原始任务文本。
- state/action：EEF9D + Sharpa22D；保留原始16×31预计算action chunk，不从时间戳重建，也不将absolute_target_action替代action。
- 模型容量保持55D padding，通过mask监督31个有效维度；标注频率30Hz。
- 转换保留原有RGB分辨率和原始提示词；上游数据含多个试管操作提示，不强行全部改写成pick-and-plug。
- `experiment_split.json.validation_sources`按原始source_episode_id划分，保持同一demo的所有片段在同一集合。
- normalization只拟合训练集，排除action_is_pad；生成dataset_manifest.json并登记统计文件哈希。
- 当前pilot的624/70帧来自同一demo，仅用于链路烟测，不是正式训练/验证划分。

## 正式配置

`lingbot_trex.yaml`是可展开路径变量的正式配置模板，`prepare.py`生成每次运行的具体config.yaml。

|参数|首阶段配置|
|---|---|
|起点|官方lingbot-vla-v2-6b，完整加载alignment架构|
|训练|8GPU FSDP2、BF16、Muon、seed42|
|batch|单卡16×8卡×累积8=global1024（与RoboTwin正式配置相同）|
|学习率|峰值1e-4，3%预热（90步）后cosine降至1e-5于第3000步；routed expert组按√(32/4)放大（峰值约2.83e-4）|
|停止/保存|3000步（77373帧/1024=75步/epoch，约40 epoch），每500步保存完整DCP；scheduler horizon=3000|
|图像辅助目标|保留current/future depth/video alignment，不接触觉|
|吞吐设置|compile开启、full shard、无gradient checkpointing、workers4；rmpad关闭，OMP/MKL/OpenBLAS线程各1，独立缓存|

单卡1/global8/无compile的旧配置约3样本/秒（global1024时约340秒/步）；本配置在lyg2087 8×A100实测约15秒/步（约70样本/秒），3000步约12.5小时。cosine在3000步退火结束，若继续训练需重新设定schedule，不能直接沿用horizon续训。num_train_epochs=40只作为上限，保证不先于max_steps=3000停止。
本轮不自动启用HF导出或真机控制；DCP用于完整训练恢复。

## 环境与本机路径

复用已有Python3.12、PyTorch2.8.0+cu128、CUDA12.8、LeRobot v3训练环境；不修改共享环境。
复制`paths.env.example`为被忽略的`paths.env`，填入所选计算节点上已有资产路径。机器位置见[资产清单](ASSETS.md)。

```bash
export LINGBOT_PATHS_FILE=/absolute/path/to/trex/paths.env
set -a
source "$LINGBOT_PATHS_FILE"
set +a
source Training/activate.sh
```

## 数据到齐后的准备

只在可见这些共享目录的计算节点运行；不把大数据搬到RBS-PC或SG relay。
`archive_manifest.json`记录来源、43254159360字节以及完整SHA256/MD5。

```bash
python Training/trex_lingbot/archive.py verify --chunks-root /absolute/staged/chunks
# 目标目录必须全新；流式读取分块，不生成另一份43GB tar。
python Training/trex_lingbot/archive.py extract \
  --chunks-root /absolute/staged/chunks --output-root /absolute/new/extracted
python Training/trex_lingbot/convert_trex_json_to_lerobot.py \
  --source-root /absolute/new/extracted --output-root /absolute/new/lerobot
```

更新TREX_DATASET为新的lerobot根目录。正式prepare会拒绝缺少源demo划分manifest、统计哈希不匹配或单demo pilot的数据。
先用正式全量数据做4步短测，再启动正式3000步：

```bash
bash Training/trex_lingbot/launch.sh --run-dir /absolute/new/full-data-smoke \
  --stop-step 4 --save-steps 2
bash Training/trex_lingbot/launch.sh --run-dir /absolute/new/formal-0to3000
```

启动前重新核对hostname、GPU和磁盘空间。默认8卡；每次新目录，不覆盖既有checkpoint。
`prepare.py`复制固定版本官方源码、应用loader.patch和严格checkpoint补丁，再快照训练入口与History依赖；不修改vendor目录。
仅准备而不占用GPU：`python Training/trex_lingbot/prepare.py --run-dir ...`。

## 完整恢复与烟测

```bash
bash Training/trex_lingbot/launch.sh --run-dir /absolute/new/resume500 \
  --resume-checkpoint /absolute/old/output/checkpoints/global_step_500 \
  --resume-step 500 --stop-step 3000
# 仅允许短pilot，禁止把pilot配置用于长训。
bash Training/trex_lingbot/launch.sh --run-dir /absolute/new/pilot-smoke \
  --allow-pilot --stop-step 4 --save-steps 2
```

恢复要求model/.metadata、optimizer/.metadata和8份extra_state；恢复model、optimizer、LR、数据游标和四类RNG。
mid-epoch迭代器重建保护Torch CPU RNG；源码记录显式data_epoch/data_epoch_step。详见[已完成的B6验证](../../Results/smoke/trex-rgb-20261024/README.md)。
对照已有连续0→4烟测与step2→4恢复（reference/resumed均为包含training_metrics.jsonl及checkpoints/的output目录）：

```bash
python Training/trex_lingbot/verify_resume.py \
  --reference-run /absolute/continuous/output --reference-log /absolute/continuous.log \
  --resumed-run /absolute/resumed/output --resumed-log /absolute/resumed.log \
  --output /absolute/new/verification.json
```

该工具检查严格加载日志、8 rank首批指纹、逐步数值和最终数据/RNG状态；全量模型/优化器张量比较的既有证据见烟测报告。
转换会保留val供后续离线评估；当前训练入口不自动计算验证集task成功率。

完整DCP约50GiB/份，3000步每500步共6份；保留足够空间，不自动删除旧checkpoint。

```bash
python -m unittest Training.trex_lingbot.test_pipeline -v
```

本分支的启动/保存/恢复独立复验见[打包检查](../../Results/smoke/trex-branch-package-20261024/README.md)。

## 真机部署边界

训练完成后仍需：导出推理权重/配置/统计，接入两路RGB和31D状态，反归一化16×31动作，核对EEF表示/坐标系/单位与Sharpa关节顺序，接入UR5e和手的执行循环。
仓库RTC目前是RoboTwin接口，不能直接作为UR5e+Sharpa控制器。先做离线观测推理一致性核对，再进行受控真机试验；短训通过不代表task成功率。
