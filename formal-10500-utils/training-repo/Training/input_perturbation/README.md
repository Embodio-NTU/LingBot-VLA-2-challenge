# 状态与视觉特征扰动

三项在模型中独立开关，默认不启用；参数示例见 [default.yaml](default.yaml)。`prepare.py` 把实现安装到新运行目录的源码副本，官方 `Competition/Code/` 保持原样。既有 V6 / V2b 像素增强可与这些扰动组合，但旧 `data.aug.state_noise` 必须关闭，避免重复加噪。

| 项目 | 示例参数 | 接入位置与行为 |
| --- | --- | --- |
| A 状态噪声 / 丢弃 | `joint_std: 0.03`、`gripper_std: 0.0`、`drop_p: 0.25` | 状态已归一化、标签已构造后，进入 state projection 前。逐样本整体替换为可学习空状态；原动作监督不变 |
| B 视觉 token 遮挡 | `ratio: [0.1, 0.3]` | 视觉编码器和 token merger 之后，语言模型之前。以可学习向量替换 patch，不删除或重排 token |
| C 相对特征噪声 | `relative_std: [0.05, 0.1]` | 同一视觉入口，对主嵌入及每层 DeepStack 特征分别加高斯噪声，再执行 B |

当前支持 RoboTwin 的归一化填充布局：双臂关节为 `0:12`，夹爪为 `28,29`，其余为填充。原始 14 维状态的夹爪下标 `6,13` **不能**用于此处。高斯噪声只作用于显式列出的真实维度；空状态的填充维度固定为零。`joint_std` 可设为 0.02–0.05，`drop_p` 可设为 0.2–0.3。

B 每个样本采样一个遮挡比例，各有效相机独立随机选择对应数量的 patch（数量取最近整数）。目前实现随机单 token 遮挡。主嵌入和全部 DeepStack 分支共享同一掩码，但各有可学习掩码向量，避免旁路重新注入被遮挡 patch 的原特征。不修改语言 token、视觉起止 token、缺失相机掩码、attention mask、`image_grid_thw` 或 mRoPE position IDs，因此 VLM 与动作专家都会接收到扰动后的视觉条件。

C 每个样本采样比例 `r`，每个 token 使用 `sigma = r × sqrt(mean(x²))`；因此噪声的期望平方范数为原特征平方范数的 `r²`，不是每个通道直接使用整个特征范数。尺度从特征上 detach；采样和范数计算使用 FP32，输出恢复输入 dtype。全零特征保持零。各 DeepStack 层独立采样高斯噪声。

所有操作在 `.eval()` 下严格关闭，不消耗扰动 RNG；官方部署入口已调用 `.eval()`。可学习向量注册在模型内，参与优化和 checkpoint 保存。所有新增参数都是一维，现有 Muon/AdamW 划分会将其交给 AdamW。教师输入和目标生成路径不变。旧的单独启用模式下，模型扰动独立于 `data.aug.sample_p`；下述高难配置使用统一门控。

## 高难任务的共享clean分支

`finetune_hard_p1p2_v6.yaml` 已内置A/B/C和 `data.aug.mixture`：50%样本完全clean，另外50%中V6/A/B/C分别按70%/70%/70%/30%独立触发。`sample_p=1`，避免重复抽取V6总开关。A的25%空状态是A启用后的条件概率，总概率8.75%；夹爪不加高斯噪声，但整体空状态替换包含夹爪。

数据加载器按seed/epoch/global-frame的独立哈希流生成 `[branch,V6,A,B,C]`，经collator、policy、flow forward传至状态和视觉入口；模型要求该布尔张量存在，缺失即报错。clean分支强制关闭全部扰动。四项独立意味着增强分支允许全部关闭，至少50.945%总样本无扰动；不是固定batch配额。同一frame/epoch重复采样沿用组合，具体模型噪声使用Torch RNG。

高难profile的prepare对9500首次切换自动启用新增向量迁移；从本阶段checkpoint恢复时配合`--resume-dataloader`自动关闭迁移、严格恢复新增向量及动量，同时核对mixture参数。完整命令见 [接替说明](../hard_tasks/HANDOFF.md)。

## 启用与恢复

使用当前任意训练 profile，额外传入配置即可。例如从已有 V6 起始 checkpoint 首次启用 A/B/C：

```bash
export LINGBOT_PATHS_FILE=/absolute/path/to/paths.env
bash Training/launch.sh \
  --profile finetune_v6 \
  --run-dir /absolute/new-run-directory \
  --input-perturbation Training/input_perturbation/default.yaml \
  --initialize-input-perturbation
```

停止步数、完整 DCP 路径、起始步数仍由原 profile、`paths.env` 和 `--resume-step` / `--stop-step` 控制；学习率周期保持 50000。仅组装不启动时，在加载路径环境变量后，使用相同选项调用 `Training/prepare.py`。

`--initialize-input-perturbation` 仅用于**首次从不含新增可学习向量的旧 DCP 切换**，限 DCP/FSDP2。加载前检查旧模型全部键与当前模型去除新增向量后的键严格一致；已有 optimizer state 完整加载并检查参数组顺序；仅新增向量及其 AdamW 动量、step 初始化为零。不会开启 `allow_partial_checkpoint`，缺少其他模型权重或优化器动量仍失败。scheduler、dataloader、global step 和 RNG 继续由统一入口恢复并校验。

从已经包含新增向量的 checkpoint 重启：继续传入相同扰动配置，**去掉** `--initialize-input-perturbation`，并按实际保存点设置 `RESUME_CHECKPOINT` / `--resume-step`。使用正常严格恢复，已保存的扰动配置也会核对。首次从官方 HF 基座开始（`--resume-step 0`）不使用迁移选项。只启用不含新参数的高斯噪声时也无需该选项。

推理应使用 prepare 生成的模型源码及其保存的 config，使新增参数能被完整加载；之后 `.eval()` 自动关闭所有扰动。不要用未安装本模块的官方源码直接加载含新增参数的权重。部署导出和实际多卡训练仍需在目标环境验证。

## 验证与范围

```bash
PYTHONPATH="$PWD/Training:$PWD" python -m unittest \
  Training.input_perturbation.test_input_perturbation \
  Augmentation.V6.test_v6 -v
```

本地 16 项新增测试和 5 项 V6 回归通过；详情见 [验证记录](../../Results/smoke/input-perturbation-20261021/README.md)。包括实际安装后的 prefix 方法执行、完整 prepare、可学习参数梯度、BF16、RNG 重放、`torch.compile` fullgraph/AOTAutograd，以及单进程 DCP 保存/迁移/恢复。尚未验证目标 PyTorch 2.8 / 8×A100 的完整模型训练、FSDP2 分片或策略成功率。

新增共享clean分支后，在B4已有PyTorch2.8环境禁用CUDA运行32项CPU测试（上述21项、6项mixture测试、5项高难采样测试）全部通过；配置组装和实际数据入口也通过。[新版验证报告](../../Results/smoke/hard-p1p2-mixture-20261021/README.md)记录概率、首次迁移及后续恢复配置检查。尚未执行真实6B模型8卡训练。

这些是训练正则化机制，未引入 randomized 数据、外部图像或物体合成。已有规则摘要没有逐项确认特征空间扰动与可学习 token 替换的参赛许可；本文不作提交合规认定，原 profile 的实验标记继续保留。
