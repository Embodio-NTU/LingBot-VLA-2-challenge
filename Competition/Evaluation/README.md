# 官方仿真与评测资源入口

- [RoboTwin2.0 项目主页](https://robotwin-platform.github.io)
- [官方数据/素材仓库](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)
- [LingBot-VLA 官方 RoboTwin 准备说明](../Code/lingbot-vla-v2/experiment/robotwin/README.md)
- [上游评测命令](../Code/lingbot-vla-v2/README.md#robotwin-deployment)

[simulation_assets.manifest.json](simulation_assets.manifest.json) 从 reference 拆出，包含 `background_texture.zip`、`embodiments.zip`、`objects.zip` 三个资源条目。它们服务于仿真环境，不属于指定 clean demonstration 训练数据；本地未包含 ZIP。

正式要求：50 tasks × clean/randomized 两个 setting × 100 次 = 10000 次。按官方模板记录每任务测试次数与成功次数，并提交对应权重、eval.sh 参数与复现细节。现有 `Results/` 中的探索评测与历史快照保持原标签，不因本次整理成为正式成绩。
