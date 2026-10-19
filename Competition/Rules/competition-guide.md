# 官方赛题信息整理（用户提供）

来源：用户在本次整理会话粘贴的赛事资源、任务说明与提交要求。以下按用途重排，不是网页逐字存档。入口：[大赛页面](https://tianchi.aliyun.com/competition/entrance/532514)。

## 指定资源

| 资源 | 官方链接 |
| --- | --- |
| 指定模型 HF | https://huggingface.co/robbyant/lingbot-vla-v2-6b/tree/main |
| 指定模型 ModelScope | https://modelscope.cn/models/Robbyant/lingbot-vla-v2-6b |
| 模型介绍 | https://technology.robbyant.com/lingbot-vla-v2 |
| 模型代码 | https://github.com/Robbyant/lingbot-vla-v2 |
| RoboTwin 主页 | https://robotwin-platform.github.io |
| RoboTwin 数据集 | https://huggingface.co/datasets/TianxingChen/RoboTwin2.0 |

## 线上初赛

仿真必做任务是决赛晋级的主要评审依据。基于指定 LingBot-VLA 2.0 预训练模型训练调优，统一使用 RoboTwin 2.0 Aloha-AgileX 的 50 个任务 clean 数据，每任务 50 条。randomized 数据禁止参与训练。

允许调整训练参数、训练策略、数据处理、模型结构或推理策略，具体边界见[规则解读](simulation-rules.md)。结果覆盖 50 个任务的 clean 和 randomized 两个 setting，每个任务在每个 setting 测试 100 次。

可选真机 Demo 用于体现实际落地能力，不限制场景、任务、数据和机器人本体；这些自由度属于可选真机任务，不能套用于必做仿真训练。Demo 应体现新颖性、挑战性、工程实现与完成效果，禁止人工遥控、剪辑伪造和硬编码。不设固定分值，主办方结合质量作为筛选参考。

初赛材料需在 **10 月 26 日 24:00** 前通过天池入口提交一个 ZIP；公开规则解读正文明确年份为 **2026**。用户提供文本未声明截止时区，实际以平台显示为准。材料与目录见 [submission.md](submission.md)。

## 线下决赛

晋级队伍在统一线下空间完成真机黑客马拉松，任务于开幕当天公布。主办方提供机械臂、数采设备、物料、标准预采数据、边缘推理算力与技术支持。团队基于 LingBot-VLA 2.0 完成按需采集、模型适配、现场调试及推理，按真机效果评分。

拟定流程：Day 1 签到、规则宣讲、设备领取与环境调试；Day 2–3 模型适配与真机评测，第三日下午关闭评测和提交通道并核定成绩、颁奖。最终日程以组委会赛前通知为准。

## 小红书创作活动

可发布参赛心得、技术分享、调优复盘、真机开发过程或 Demo 等原创内容，添加 `#灵波开发者`、`#LingBot`。在提交材料中填写发布账号名称与公开笔记链接，用于统计与人气奖评选。
