# Embodio 16000 复现与调优说明

## 复现边界

训练只读取 RoboTwin 2.0 Aloha-AgileX 的官方 clean demonstrations：50 tasks × 50 clean episodes = 2500 episodes。随机化评测场景只用于评测，不进入训练。请从官方发布的指定基座 `robbyant/lingbot-vla-v2-6b`、对应 tokenizer、MoGe/DINO teacher 和固定版本 clean 数据开始；上游源码和训练参数说明随 `02_代码材料/src/lingbot-vla-v2/` 提供，权重和数据在外部准备。

## 训练顺序

按 `02_代码材料/README.md` 的六个配置顺序运行。续训阶段必须从上一步的**完整 DCP**开始，且 `RESUME_CHECKPOINT` 的 global step 与配置一致：1000、8000、9500、10500、13500。最后配置的 `max_steps: 16000` 是正式选定的停止点，`save_steps: 500`。

10500 以后使用统一的 clean 采样流：任务先按三层权重抽样，再在指定任务内按歧义帧条件概率抽样，歧义帧全局占比受 30% 上限约束。`configs/task_weights_10500.json` 与 `configs/task_weights_16000.json` 是由评测快照导出的可审计权重清单。所有新增输入扰动和历史注入只在训练模式启用，推理 `.eval()` 不启用。

## V6 与强视觉增强

V6 保留 regular noise 的浅色 procedural overlay，并叠加颜色/几何/光度退化、遮挡和已存在的指令替换；不做背景纹理替换、物体 Copy-Paste/CutMix、物体插入/删除/替换或 segmentation 合成。几何增强同步作用于 teacher，非几何增强只作用于 policy 输入。最后 13500→16000 配置在 10% global clean 桶之外使用强视觉对照参数：色彩/色温、轻微缩放平移、避开启发式保护区的矩形遮挡、噪声、互斥模糊；保护区是图像退化的安全启发式，不依赖仿真 segmentation。这里的“规则边界”是实现约束说明，不代表主办方对该实现作出额外认证。

## 输入扰动和历史注入

9500→10500 配置中的 A/B/C 分别是归一化关节噪声和可学习空状态、保持 mRoPE/DeepStack 长度不变的视觉 patch mask、按特征 RMS 的相对高斯噪声。三类 gate 由同一 clean/augmentation 分支产生，互相独立。10500 后 control 分支保留历史 sidecar 的 FK 驱动目标表示、门控 residual、独立历史 AdamW；对照组不注入历史，视觉和主干设置相同。

## 评测

官方评测应覆盖 50 tasks × {clean, randomized} × 100 valid episodes = 10000 episodes，并保留每任务分母、成功数、invalid_env/runtime_error、checkpoint、seed、场景版本和推理版本。`eval.sh` 启动单个 GPU worker；8 个 GPU 各自使用独立 `EVAL_RUN` 子目录和 `GPU_ID`，由外部调度器写入 `node.json`/`groups.json`。评测 adapter 默认 combined、H=50、flow=10、k=35，服务器会核对模型和部署元数据。训练探索的 10 回合/任务结果不得直接填入正式结果。

## 运行记录

每次训练 run directory 会写解析配置、数据列表哈希、源码哈希和 checkpoint provenance。不要把数据、模型、sidecar、仿真缓存或运行输出复制进 Git；提交 branch 的模型权重目录保持空置。`01_评测结果/results.json` 已按用户提供的官方 JSON 模板填写，team_id 为 `1385359`。

## 16000 最终评测记录

50 个任务 × clean/randomized × 每单元 100 个有效回合已收齐，6825/10000（68.25%）；clean 4407/5000（88.14%），randomized 2418/5000（48.36%）。每单元由此前 10 个有效回合和新补 90 个组成，seed 不重复。无效环境、运行错误、复用数据范围以及实际服务和权重核验收据见 [评测报告](evaluation16000/README.md)，逐任务结果与逐回合明细均可离线复核。
