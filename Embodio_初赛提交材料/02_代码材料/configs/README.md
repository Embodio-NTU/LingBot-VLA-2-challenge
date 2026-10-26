# Submission configs

The YAML files are portable recipes. `${MODEL_PATH}`, `${TOKENIZER_PATH}`, `${MOGE_PATH}`, `${PROCESSED_DATA}`, `${RAW_DATA}`, `${RESUME_CHECKPOINT}` and `${HISTORY_SIDECARS}` are supplied by a private `paths.env`. `task_weights_10500.json`, `task_weights_16000.json` and `task_weights_16250.json` are tracked small manifests; generated DCPs and sidecars are not.

Training robot mapping is generated from `../src/Training/data/robotwin.yaml`. Evaluation model and robot configs are included in `../deployment/configs/inference.yaml` and `../deployment/configs/robot_configs/robotwin.yaml`, alongside `robotwin_norm.json`; this deployment subdirectory preserves the reviewed wrapper's relative-path contract. The upstream mixed-data example configs are not submission recipes.

## clean 任务优先级与采样

任务优先级结合 clean demonstration 自身统计量与人工对 release `seen` 指令任务语义的分类。人工分档作为固定配置提供；统计平衡与帧标记则按下述公式及包内代码计算。P1/P2/normal 是训练采样优先级，部分任务分档依赖人工语义判断，不由一个通用的轨迹统计阈值决定。所有层均只调整原 clean 数据的抽取频次，保持原动作监督标签。

| 阶段 | 任务数与分档 | 任务权重 | 任务内采样 |
| --- | --- | --- | --- |
| 9500→10500 | 48：35 P1、13 P2 | 基础权重 4:1；按操作类别频次平衡，保留层预算 140:13 | 按 clean `seen` 指令的目标类别/颜色频次平衡 episode，再均匀抽取 episode 内帧 |
| 10500→13500 | 50：8 P1、36 P2、6 normal | 2.0、1.0、0.7；总权重 56.2 | 指定任务应用 clean 轨迹歧义帧条件采样 |
| 13500→16000 | 沿用上一阶段分档 | 对固定六任务乘 1.25；总权重 58.7 | 沿用同一歧义标记和 30% 全局上限 |
| 16000→16250（D） | 沿用三层任务优先级 | 按 clean 任务语义人工调整固定权重；总权重 66.39125 | 沿用同一歧义标记和 30% 全局上限 |

前一阶段的固定表为 `../src/Training/data/hard_p1p2_v6/manifest.json`；10500→13500 和 13500→16000 阶段分别读取本目录的 `task_weights_10500.json` 和 `task_weights_16000.json`。后者的 `clean_priority_multiplier` 为 `hanging_mug`、`move_can_pot`、`pick_diverse_bottles`、`put_bottles_dustbin`、`put_object_cabinet`、`turn_switch` 设置 1.25，其余为 1.0；这只是任务级乘数，不改变任务分档。

### 可计算的统计平衡

9500→10500 使用有界逆频率因子 `b(n, a) = clip(sqrt(a/n), 0.8, 1.25)`。在每个固定 P1/P2 层内，`n` 是某操作类别的任务数，`a` 是该层各操作类别的平均任务数；最终任务权重为 `base_weight × tier_task_count × family_factor / sum(family_factor)`，因此仍保留基础层预算。

每任务的 50 个 episode 按已记录的 `target_category` 和 `target_colors` 分别统计频次，应用相同的有界逆频率函数，两个因子取几何平均并在任务内归一化。颜色为 `unspecified` 的 episode 使用颜色因子 1.0，且不参与颜色频次计数。最终帧概率为 `task_probability × episode_conditional_probability / episode_length`。这些标签是从 clean `seen` 指令提取的文本语义；每条指令哈希与匹配计数随 manifest 保存，详见 [hard manifest 说明](../src/Training/data/hard_p1p2_v6/README.md)。

10500 之后，任务概率为 `weight / sum(weight)`，其中 13500→16000 阶段 `weight = base_task_weights[tier] × clean_priority_multiplier`。帧级标记由 `History/prepare_v2.py -> History/ambiguity.py` 从 clean `joint_action/vector` 计算：主关节前后各 3 帧平均差分反号且幅度均至少 0.002、臂关节差分 L2 小于 0.002 的连续至少 3 帧停顿，以及归一化夹爪跨 0.5 阈值；反转/夹爪事件向两侧扩展 10 帧。阈值以记录帧为单位。

`History/paired10500/sampling.py` 在固定的 `click_alarmclock`、`click_bell`、`lift_pot`、`move_can_pot`、`press_stapler`、`stamp_seal` 六任务中使用这些标记；其他任务均匀抽帧。该集合与 13500→16000 阶段的六任务乘数独立。若任务内标记帧比例为 `f`，标记抽样概率为 `m*f/(1-f+m*f)`；请求 `m=2.0`，必要时降低 `m`，使全局标记帧占比不超过 30%，同时保留任务边际采样概率。

### 配置核验与续训

从代码目录执行 `python3 -B scripts/verify_sampling.py`，可从固定人工分档、已记录的 clean 指令语义计数和六任务乘数重新计算任务/episode 概率，并核对 clean 指令哈希、任务集合、帧区间与来源文件哈希。它核验可计算的采样部分，直接使用配置中的任务分档，不重新判定人工优先级。训练使用固定 JSON；实际数据/sidecar 准备见 [数据说明](../assets/README.md)。

`source_sha256` 的键相对 `src/`，内容哈希由 `SOURCE_MANIFEST.sha256` 一并固定。采样器的 checkpoint contract 包含完整 manifest 字节哈希；同阶段续训须使用保存时完全相同的 manifest，不能只比较数值后跳过哈希校验。9500、10500、13500、16000 四个阶段切换处按 YAML 明确设置 `resume_dataloader_state: false`，恢复模型/优化器/scheduler/RNG 并重新开始该阶段的采样游标。

D 组使用 `task_weights_16250.json` 中的固定人工语义权重，任务概率仍为 `weight / sum(weight)`；不运行任务分档生成器。`depth_d_16250.yaml` 保留原训练的 500 步深度损失爬坡，在 16250 保存点停止；对应调度系数为当前深度 0.017、未来深度 0.022。MoGe 教师保持冻结，仅用于辅助回归目标。包内 `Training/depth_priority/` 提供调度和训练源码接入，`prepare.py` 会在新运行目录安装；推理结构保持 control。
