# 10500 → 13500 配对续训

基于main的History v2，正式入口为 `Training/configs/history_10500.yaml` 和 `control_10500.yaml`。
第三组为 `Training/configs/visual_control_10500.yaml`，在独立 B8 上并行运行，保留历史组全部非图像设置。
完整10500 DCP保留模型1713个tensor（含5个已学习输入扰动向量）、Muon/AdamW参数组、scheduler及CPU/CUDA/Python/NumPy RNG。改变任务集合时两组统一从新采样流epoch0开始；后续恢复严格检查采样contract。

## 任务与帧

`Training/data/history10500/task-weights.{json,csv}` 来自10500固定1000回合探索评测（clean432/500，randomized214/500）。只用成功率定义任务权重，训练素材仍是官方2500个clean episodes。8个P1各2.0、36个P2各1.0、6个普通任务各0.7，总权重56.2。旧P1最多降至P2；31项新旧差异在JSON的 `label_changes` 中。

先抽任务，再在任务内抽帧。歧义任务沿用历史k/抖动诊断集合：click_alarmclock、click_bell、lift_pot、move_can_pot、press_stapler、stamp_seal；参见 `History/evaluation/statistics.py:C_TASKS`、`Results/diagnostics/`。标记采用同一clean目标轨迹上的反转±10、停顿、夹爪切换±10。默认倍率2，优先保持任务占比，其次将这些指定任务的标记帧占比限制在30%；必要时降低倍率。未选任务的通用事件标记不作为歧义采样类别。

每epoch先固定任务抽样数，再在各任务内按配额抽标记帧；取整保证全epoch实际标记占比不超上限。训练日志 `PAIRED_SAMPLING_REPORT` 报告每任务实际计数、设计占比、均匀任务2%和均匀帧基准。随机前缀允许统计波动。两组seed42，采样算法/任务顺序一致。

## 扰动与优化

原视觉门控完全保留：50%视觉clean桶，另50%内V6/B/C独立条件概率0.7/0.7/0.3。B已存在，所以不添加第二套10%token遮挡。视觉参数与门控不爬坡。

第三组图像使用共享全局10%clean标记，其余90%进入加强V6。token B/C、状态计划、历史计划以及指令文本替换门控与A/B完全相同。增强参数显式写在 `strong_visual`：色彩/色温80%、仿射50%、矩形遮挡请求95%、高斯噪声50%、椒盐15%、互斥高斯/运动模糊25%/10%。已有JPEG30%、质量40–90保留，regular noise保留。未指定噪声强度取像素sigma3–12、椒盐比例0.001–0.01、模糊sigma0.3–1.5/核5、运动核3–7。

矩形保护区由当前/未来RGB的边缘和Lab颜色启发式取并集，不使用仿真segmentation或额外预训练模型；不是语义前景准确性保证。找不到安全区域时跳过，95%是请求概率，日志记录实际矩形数量和保护比例。属于图像退化/遮挡实验；不将内部规则解释当作官方认证。

跨主机 torchvision v2 uint8缩放在AVX512与AVX2上产生1–2灰度差异，三组统一 `ATEN_CPU_CAPABILITY=avx2`、`PYTHONHASHSEED=42`。真实8rank首批A/B全部字段与CUDA RNG已逐字节验证一致。第三组仅允许图像和图像增强统计不同。

初始运行在每个1000步里程碑等待同一clean配对门控。2026-10-22 用户改为评测不阻塞训练：`continue_ungated.py` 按审计后的计划从各组完整 checkpoint 接续，在12500、13500保存并自动继续，不读取评测门控，也不因评测自动回退或减半学习率。C 的失败段使用独立 recovery 目录，保留旧产物；没有完整 checkpoint 的未保存进度必须重跑。

`evaluate_async.py` 独立读取成功保存的里程碑记录，用记录中的真实运行目录开展评测和探针；失败仅记录，回退建议只作报告参考。探针在a3 GPU1独立运行，快速评测分别使用GPU2–3、4–5、6–7；GPU0不占用。原 `runner.py` 保留供旧实验追溯，新实验采用哪个控制器以现场交接记录为准。

另用独立随机流在原视觉clean桶中抽20%得到全局10%clean桶。这些样本不加任何新扰动，A历史正常输入。其余样本的新状态模式为70%原样、20%关节噪声、10%空状态；最终sigma0.02且夹爪不加噪。历史整体drop25%时否决空状态替换；B也抽相同shadow dropout以保证状态输入一致。否决后实际空状态比例低于9%，监控同时记录requested/applied。

历史保留时抖动和位置噪声开启，scale40%、oscillation25%、pause15%、逐帧invalid10%，各自独立。新扰动概率和连续幅度在前300更新内线性增长，视觉不参与。有效历史不足2帧不注入。相对量参考始终为原始未加噪current drive target。

主干原cosine50000不重启；视觉编码器不改倍率。历史独立AdamW（betas沿用v2、WD0），1e-3峰值、100步warmup、3000更新末降至3e-4。门控 `0.5*tanh(theta)` 初值0.02，两个投影正常初始化，FP32残差相加。B不创建历史encoder/optimizer。

rank extra_state中的 `history` 包含arm、更新步、共同新扰动RNG及A历史encoder/optimizer/RNG。历史分支在主干FSDP外，确保原10500优化器键结构不变。

## 核验

`python -m History.paired10500.audit --checkpoint FULL10500 --config Training/configs/history_10500.yaml` 只读检查全部rank、DCP元信息和原视觉配置。CPU测试为 `History.paired10500.test_schedule`、`History.tests.test_prepare_profiles` 及History v2既有回归。

离线固定探针由同一dataset/collate生成，独立进程运行，比较正常、关闭、别回合、振荡历史。探针失败只记录，不控制训练。真实GPU恢复、全模型零门控一致性、保存/恢复及训练启动状态以 `Operations/history-10500-next-20261021/` 的现场记录为准。
