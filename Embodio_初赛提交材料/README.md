# Embodio 初赛提交材料

## 默认方案：LingBot-VLA + PrismWAM-Star

本次默认提交为团队微调的LingBot-VLA step-10500与PrismWAM-Star融合方案。**PrismWAM-Star基础checkpoint来源：Hugging Face `THUSI-Lab/PrismWAM-Star`，使用`robotwin`权重，固定revision `4bee934a2e0c3b0244afadf0821e990e738d4c78`。** 团队融合训练后的参数区别于公开原始checkpoint；训练链路为V2 step405初始化V3、再训练500步，V2/V3合计905步。

PrismWAM-Star提供深度和动作模块，LingBot视觉语言prefix接入其深度端口。实现、环境及资产准备见[融合代码说明](02_代码材料/src/fusion/README.md)和[融合复现报告](04_复现与调优说明/prism_fusion_report.md)。配置好相应环境变量后，从代码目录执行：

```bash
cd 02_代码材料
bash train.sh v2
bash train.sh v3
bash eval.sh
```

上述默认入口均选择`prism_fusion`；也可显式传入`--variant prism_fusion`。两个训练阶段各使用说明中指定的新输出目录。

## Fallback：独立LingBot D16250

考虑到PrismWAM-Star本身是较强的公开baseline，若赛方认为融合方案不符合比赛从LingBot-VLA出发微调的初衷或相关规则，请视为我们仅提交**独立D16250 checkpoint**，使用其配套结果和复现材料评审。最终采用哪套方案，以赛方判定为准。

两套实现已通过统一入口选择，无需复制另一套完整package。按[代码README的D16250章节](02_代码材料/README.md)配置fallback环境后，从代码目录执行：

```bash
bash eval.sh --variant lingbot_d16250
# 训练按D16250章节的七个profile顺序执行，例如最后阶段：
bash train.sh --variant lingbot_d16250 --profile depth_d_16250 --run-dir /absolute/runs/depth-d-16250
```

| 材料 | 默认Prism融合 | D16250 fallback |
| --- | --- | --- |
| 评测结果 | `01_评测结果/results.json`，同份归档`prism_fusion/results.json` | `01_评测结果/lingbot_d16250/results.json` |
| checkpoint位置 | `03_模型权重/prism_fusion/checkpoint/` | `03_模型权重/checkpoint/` |
| 评测预算和总体结果 | 808/1000（80.8%），每任务/setting10回合 | 6788/10000（67.88%），每任务/setting100回合 |

融合结果不视为官方10000回合预算已完成；两套权重和结果不混用。融合权重整合与对应`VERIFIED.json`按交付安排另行补充，D16250既有校验记录保留。缺少融合资产时，默认入口报错，不会静默切换到fallback。
