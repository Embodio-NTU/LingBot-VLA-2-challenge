# 外部模型和 clean 数据

从 Hugging Face 官方仓库按本目录的模型/clean manifest 的 repo、revision、文件名下载；LFS 文件验证 SHA256 与字节数，普通 Git 文件验证 Git blobId。基座必须是 `robbyant/lingbot-vla-v2-6b`，不是后训练的 `lingbot-vla-v2-6b-robotwin`。基座附带 LingBot-Depth 和 DINO-Video teacher；Qwen manifest 只要求 tokenizer/config，MoGe 单独提供 depth teacher。评测仅需要提交导出和 Qwen tokenizer/config，训练才需要完整基座及 teacher。

模型下载和逐文件校验入口（目标目录必须尚不存在）：

```bash
"$MODEL_ENV/bin/python" -B scripts/download_assets.py --kind base --output /absolute/models/lingbot-vla-v2-6b
"$MODEL_ENV/bin/python" -B scripts/download_assets.py --kind qwen --output /absolute/models/Qwen3-VL-4B-Instruct-config
"$MODEL_ENV/bin/python" -B scripts/download_assets.py --kind moge --output /absolute/models/MoGe-2-vitb-normal
```

clean ZIP 清单固定 `TianxingChen/RoboTwin2.0@3dc3b798668feb99ac61cc9086d84cbcc3d79186`，仅下载 `dataset/<task>/aloha-agilex_clean_50.zip`。清单中的历史 inventory 状态不是当前磁盘验收；必须运行校验脚本。不要将上游 README 中 randomized 转换示例用于训练。

以下命令从 `02_代码材料/` 执行。路径均替换为本机包外目录：

```bash
export CLEAN_ARCHIVES=/absolute/data/clean-archives
export RAW_DATA=/absolute/data/clean-raw
export PROCESSED_DATA=/absolute/data/clean-lerobot
export CONVERSION_WORK=/absolute/work/clean-conversion
export ROBOTWIN_CONVERSION=/absolute/work/RoboTwin-offline-conversion
"$MODEL_ENV/bin/python" -B scripts/download_assets.py --kind clean --output "$CLEAN_ARCHIVES"
"$MODEL_ENV/bin/python" -B scripts/prepare_clean.py --archives "$CLEAN_ARCHIVES" --raw "$RAW_DATA"
git clone https://github.com/RoboTwin-Platform/RoboTwin.git "$ROBOTWIN_CONVERSION"
git -C "$ROBOTWIN_CONVERSION" checkout --detach 13c3c47ff4312dd62484bcd51be034af55c062d1
while read -r robot task; do
  "$MODEL_ENV/bin/python" -B scripts/convert_clean.py --task "$task" \
    --raw "$RAW_DATA" --processed "$PROCESSED_DATA" --work "$CONVERSION_WORK" \
    --robotwin-conversion "$ROBOTWIN_CONVERSION"
done < src/Training/data/train_clean.txt
```

第一步验证 50 ZIP 和逐 episode 哈希，只解压 HDF5、只保留 `seen` 指令。第二步调用旧版本的两个离线 converter，并复用历史 LeRobot 0.4.2 适配：更新 import、显式输出 root、按 episode 数字排序、`finalize()`，关闭上传。每任务输出 `conversion_provenance.json`，中间目录保存适配 diff。两个步骤均拒绝覆盖已有输出；中断后保留部分产物，重试用新目录。

最终每任务 50 episodes，总计 2500 episodes、549787 个训练帧。历史实际产物为 LeRobot v3 布局（`data/chunk-000/file-000.parquet` 和对应 videos/meta）；sidecar 入口会核对 state/action 与 raw targets 的帧偏移，不能随意换成上游旧文档所述 v2 文件布局。先完成双环境中的模型环境；转换过程不导入或调用仿真环境。

训练和推理的 joint normalization 已分别放在 `src/Training/data/normalization.json`、`deployment/configs/robotwin_norm.json`，两者应保持同一 clean 统计。`normalization_provenance.json` 中的 train-list hash 是历史路径列表的来源哈希；移植后运行目录另存实际列表哈希。无需为换路径重新计算归一化。

## 10500 之后的 clean sidecar

control 配方使用 clean sidecar 维持 paired sampler 的一致随机流，但不启用历史编码器或 residual。用官方 Aloha-AgileX URDF 和 config，在全新输出目录生成一次，供 10500 之后各阶段共用：

```bash
export HISTORY_SIDECARS=/absolute/data/clean-sidecars-v2
robot_assets="$ROBOTWIN_INSTALL/RoboTwin/assets/embodiments/aloha-agilex"
PYTHONPATH="$PWD/src" "$MODEL_ENV/bin/python" -B -m History.prepare_v2 \
  --manifest src/Training/data/clean_episodes.manifest.json \
  --raw "$RAW_DATA" --processed "$PROCESSED_DATA" --output "$HISTORY_SIDECARS" \
  --urdf "$robot_assets/urdf/arx5_description_isaac.urdf" --robot-config "$robot_assets/config.yml"
```

输出包括 context/dense/ambiguity 数组、`normalization.json`、`sampling.json` 和 probes，统计仅由原始 2500 clean demonstrations 生成。这里的 FK normalization 是历史特征统计，与 policy joint normalization 是两个用途。URDF 和 normalization 哈希会保留在 sidecar；不要将 FK 特征写成额外环境反馈或部署历史权重。将上述数据根及 sidecar 根写入本机 `paths.env`。
