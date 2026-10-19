# 官方训练代码与 examples

`lingbot-vla-v2/` 为 [Robbyant/lingbot-vla-v2](https://github.com/Robbyant/lingbot-vla-v2) 的完整源码快照，固定 commit `be969b8fd117fb70550c5d4bf4bc328211b5b1b6`，358 文件。逐文件 SHA256 与 reference 一致，Git blob SHA1 与公开 GitHub tree 一致；所有许可证保留。

## 阅读入口

| 用途 | 官方文件 |
| --- | --- |
| 总览、安装与训练示例 | [README](lingbot-vla-v2/README.md) |
| torchrun 启动脚本 | [train.sh](lingbot-vla-v2/train.sh) |
| 训练主程序 | [train_lingbotvla.py](lingbot-vla-v2/tasks/vla/train_lingbotvla.py) |
| RoboTwin 默认训练配置 | [robotwin.yaml](lingbot-vla-v2/configs/vla/robotwin/robotwin.yaml) |
| Distributed Muon 示例 | [robotwin_dist_muon.yaml](lingbot-vla-v2/configs/vla/robotwin/robotwin_dist_muon.yaml) |
| 训练配置字段说明 | [Training_Config.md](lingbot-vla-v2/configs/vla/Training_Config.md) |
| 多数据集列表与特征/统计配置 | [数据指南](lingbot-vla-v2/lingbotvla/data/vla_data/README.md) |
| RoboTwin 数据准备与评测 | [RoboTwin README](lingbot-vla-v2/experiment/robotwin/README.md) |
| 安装脚本 | [create_train_env.sh](lingbot-vla-v2/tools/create_train_env.sh) |
| 模型下载工具 | [download_hf_model.py](lingbot-vla-v2/scripts/download_hf_model.py) |

## 从官方 example 到比赛配置需要处理的差异

1. 上游 README 明确以 clean + randomized 混合训练为例；`assets/training_data/robotwin.txt` 有 100 行，前 50 行 randomized，且 clean 部分含一个 piper 路径。参赛列表应从 [50-task Aloha-AgileX clean 索引](../Data/README.md) 构建，不能直接过滤/沿用示例列表。
2. `assets/norm_stats/robotwin.json` 是上游随混合训练示例提供的统计，不视为已验证 clean-only 统计。需按实际 clean 数据计算并更新 robot config 引用。
3. `model.model_path` 应指向指定基座，tokenizer、MoGe、depth/video teacher 路径及输出路径都需要实际配置。默认配置使用占位路径。
4. 安装、batch size、GPU 数量和分布式参数需按执行环境设置。源码原样保留，不代表这里已完成 GPU 运行验证。
5. 上游 eval command 使用 `...-robotwin` 后训练权重，比赛评测应换为参赛训练产出的 checkpoint。

本次抽取保留了官方 example 和完整内部目录结构，便于阅读与后续开发。reference 外层的 launcher、clean-only 配置、严格续训入口及 augmentation patch 均为项目实现，未混入这份上游快照。
