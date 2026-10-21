# 历史 v2 训练中断修复

本报告记录探针基础设施修复；不把离线loss当作策略成功率。第三轮A/B状态将随验收完成另行补充。训练与所有输入仍为clean-only，原实验目录全部保留。

## 中断原因

第二轮两组8001–8050更新完成后，内嵌探针在checkpoint保存前报错：`Split sizes add up to 3072 but got the tensor's size of 2304`。没有完整8050可恢复，两组从原8k重跑；不是loss发散，不降低历史学习率。

| 输入 | pixel_values（batch字段images） | image_grid_thw | 图像占位token / 视觉特征 | 当前/未来教师图像 |
| --- | --- | --- | --- | --- |
| 真实训练 / uniform | [16,3,256,1536] | [16,3,3] | 3072 / 3072 | 各[16,3,3,256,256] |
| ambiguous | [12,3,256,1536] | [12,3,3] | 2304 / 2304 | 各[12,3,3,256,256] |

每张grid=[1,16,16]，merge2后64视觉token。`precompute_grid_thw`缓存第一次调用的batch几何信息；16变12时仍用3072的split_sizes。相关五项缓存全部按批隔离，不能只改split_sizes。图像占位token由模型embed_prefix生成，未来图像仅为教师监督。

旧探针已经使用HistoryDataset和训练collator，并非手工拼图像/文本；教师图像实际是tensor，没有因tensor过滤被删除。其另一个差异是`probe_action_only`跳过了辅助loss，新实现已取消此捷径。

## 修复与验证

训练进程不再创建或调用固定探针，只训练并保存。固定样本使用同一个dataset `__getitem__`与collator，禁用图像/团队增强、历史扰动和丢弃；完整batch、供体、noise/time、当前/未来教师图像及教师target持久化并校验SHA，供所有checkpoint复用。

独立进程读取已保存checkpoint，以eval模式走完整训练loss和训练FSDP2混精度策略。禁用eval特有robby_moe捷径，保留训练fused_moe_forward；首轮离线测试发现的BF16/FP32快捷kernel不匹配错误另存。正式固定检查只在8500/9000运行，8050验收与训练每100步均不再执行探针。独立观察器确认保存完成日志后启动，探针错误只写error/index，不能终止训练或被算作正向信号。

89项CPU回归在生产环境通过。原8k完整DCP与旧history10k在**同一冻结输入**资格测试全通过，16↔12变批量多次运行正常，所有视觉token数与占位数相等，全部loss有限：

| 模型 | uniform normal（128） | ambiguous normal（96） | off（96） | other episode（96） | oscillation（96） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原8k | 0.0204576023 | 0.0191034053 | — | — | — |
| 旧history10k | 0.0172301543 | 0.0158191937 | 0.0158847730 | 0.0158296429 | 0.0158615107 |

旧10k按原target/3…30窗口取12臂关节历史；新FK表征没有误送旧encoder。这些数值不作为新方案是否续训的信号，也不作新两组配对结论。

## 证据位置

实验根：`/mnt/cyh/lingbot-history-v2-20261021T042902Z`。

- 原失败：`stage_a_gated_r2_20261021T051755214519Z`。
- 新A：`stage_a_offline_r3_20261021T062556321974Z`，B6历史/B7对照；真实8k双零门控FP32/BF16动作maxabs均0，06:29UTC开始前50步。
- 冻结输入：`offline_probe_repair_20261021T063047365637Z/inputs`；READY SHA `885d597e5a93aab55374694a6e29042138eb3c3c1692b9683fd71c3e3ad15ef2`。
- 冻结样本manifest SHA `8575b796e614ca8c0b29cea07cac3db77d090ba2a633b762f4faac3be7a9a571`。
- 资格测试：`offline_probe_repair_20261021T063047365637Z/qualification_r2_20261021T063539494411Z/{baseline8k,history10k}`。
- 新checkpoint探针：`offline_checkpoints_20261021T063746405462Z`，B8 GPU0，独立于训练进程。

模型、教师、归一化、采样权重、主干优化器/cosine50000和历史20倍LR/50步预热未因本次诊断错误改变。第三轮50步计入最终1000更新；之前失败轮次只计额外计算成本。
