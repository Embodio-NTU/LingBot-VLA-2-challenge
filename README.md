# Embodio · LingBot VLA 2 Challenge

本仓库是 **Embodio 团队参加 LingBot VLA 2 Challenge 的训练仓库**，集中维护比赛资源、baseline 微调、数据增强与实验结果。

```text
.
├── Competition/     官方规则、指定基座与 clean 数据索引、固定版本官方源码
├── Training/        baseline 到 10k、V2b finetune 配置与统一训练入口
│   ├── configs/     四个训练阶段配置
│   └── data/        clean 任务清单、归一化统计与 episode 元信息
├── Augmentation/    当前 V2b 增强、接入补丁、干扰物构建及回归测试
├── Results/         消融、评测、诊断与烟测结果
└── Operations/      本地运维记录与历史快照，已加入 .gitignore
```

模型权重、训练数据和运行输出保存在外部存储，通过路径配置接入，不随源码提交。官方源码保留原样，启动时在独立运行目录应用团队补丁。

开始使用：复制并填写 [Training/paths.env.example](Training/paths.env.example)，按照 [训练说明](Training/README.md) 选择 baseline 或 finetune 阶段，并指定全新输出目录。增强实现见 [Augmentation](Augmentation/README.md)，比赛资料见 [Competition](Competition/README.md)，实验归档见 [Results](Results/README.md)。

路径重构已通过 CPU 增强回归、真实数据读取与 8×A100 训练/保存/恢复烟测，范围和证据见 [烟测报告](Results/smoke/path-refactor-20261020/README.md)。短程烟测不代表完整训练或官方评测已完成；V2b 保留 `NOT_FOR_SUBMISSION` 实验标记。
