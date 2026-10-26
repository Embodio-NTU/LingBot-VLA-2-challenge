# Embodio 初赛提交材料

## PrismLingBot

**PrismLingBot**，是Embodio团队微调的LingBot-VLA 2 与PrismWAM-Star集成的VLM+WM+Action Expert 3-stream MOT 世界模型，我们基于对比赛任务的理解希望通过引入PrismWAM Star 为Lingbot VLA 2.0 加入显式的未来深度预测能力来增强模型对场景Physics的理解，从而达到增强 ICL 能力的目标， 这个方案的灵感也基于我们对PrisWAM Star的消融测试结果--我们发现PrismWAM Star的CLIP模块在实际推理中并不承重，模型的RGB视觉和Text主要由VAE编码的历史frame和T5编码的intruction分别承担，两者在通过Attention进入depth model，而Visually Grounded Semantic 信息没能被有效的传达，所以我们希望通过LingBotVLA 2.0的VLM理解部分的加入同时反向给PrismWAM*提供有效的Visually Grounded Semantic。 我们希望看到两者的结合可以实现一个ICL 能力更强的模型。诚然，因为初赛时间限制和设计考虑的不充分，最终仅训练900 step的模型表现并没有达到我们的预期，但仍然在Robotwin C2R task上表现出了很强的泛化能力。 


**PrismWAM-Star基础checkpoint来源：Hugging Face `THUSI-Lab/PrismWAM-Star`，使用`robotwin`权重，固定revision `4bee934a2e0c3b0244afadf0821e990e738d4c78`。** V2融合阶段仅训练adapter（投影及40层gate offsets），共405步；此后的集成策略统一称为PrismLingBot。V3从该参数初始化，再训练500步，V2/V3合计905步。  
**LingBotVLA 2.0 使用比赛指定Baseline经团队Finetune 10500 step的ckpt**

PrismLingBot集成视觉语言prefix、深度预测和动作模块；深度及动作基础模块继承自Star。V3在clean动作监督下继续训练，并采用内部冻结策略参考分支的自蒸馏正则，以限制已继承动作行为的偏移。参考分支沿用公开Star基座、绕过adapter，匹配动作与深度velocity；其计算定义及损失权重见[融合代码说明](02_代码材料/src/fusion/README.md#训练目标与内部策略参考分支)。实现、环境及资产准备见该说明和[融合复现报告](04_复现与调优说明/prism_fusion_report.md)。配置好相应环境变量后，从代码目录执行：

```bash
cd 02_代码材料
bash train.sh v2
bash train.sh v3
bash eval.sh
```

上述默认入口均选择`prism_fusion`；也可显式传入`--variant prism_fusion`。两个训练阶段各使用说明中指定的新输出目录。

## Fallback：独立LingBot D16250

考虑到PrismWAM-Star本身是较强的公开baseline，若赛方认为PrismLingBot不符合比赛从LingBot-VLA出发微调的初衷或相关规则，请视为我们仅提交**独立D16250 checkpoint**，使用其配套结果和复现材料评审。

两套实现已通过统一入口选择，无需复制另一套完整package。按[代码README的D16250章节](02_代码材料/README.md)配置fallback环境后，从代码目录执行：

```bash
bash eval.sh --variant lingbot_d16250
# 训练按D16250章节的七个profile顺序执行，例如最后阶段：
bash train.sh --variant lingbot_d16250 --profile depth_d_16250 --run-dir /absolute/runs/depth-d-16250
```

| 材料 | 默认PrismLingBot | D16250 fallback |
| --- | --- | --- |
| 评测结果 | `01_评测结果/results.json`，同份归档`prism_fusion/results.json` | `01_评测结果/lingbot_d16250/results.json` |
| checkpoint位置 | `03_模型权重/prism_fusion/checkpoint/` | `03_模型权重/checkpoint/` |
| 评测预算和总体结果 | 808/1000（80.8%），每任务/setting10回合 | 6788/10000（67.88%），每任务/setting100回合 |

融合结果不视为官方10000回合预算已完成；两套权重和结果不混用。融合权重整合与对应`VERIFIED.json`按交付安排另行补充，D16250既有校验记录保留。缺少融合资产时，默认入口报错，不会静默切换到fallback。
