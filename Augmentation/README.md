# 当前 augmentation

保留当前 V2b 部署算法：`d148a77a7b72c179c7503d3aa8719b603a009c20` 加相机键名前缀适配。正式参数在 [finetune_v2b.yaml](../Training/configs/finetune_v2b.yaml)。包含 procedural overlay、三相机干扰物、基于归一化动作的闲置手臂检测，teacher 仅做相同几何变换。新增 V4 遮挡块见[下节](#v4-遮挡块cutout--random-erasing)；没有 `occlusion` 键的配置（V1/V2/V2b）输出逐位不变。

| 文件 | 用途 |
| --- | --- |
| `augment.py` | 当前增强实现，保留部署版本的兼容分支 |
| `integration.patch` | 对固定官方源码的六文件接入补丁（V4 未改动） |
| `build_distractors.py` | 从 SHA256 校验的 clean 轨迹首帧构建干扰物库 |
| `test_augmentation.py` | 34 项 CPU 回归（含 8 项 V4），包括 2500 条轨迹映射、动作标签及 teacher 一致性 |

`Training/prepare.py` 自动复制官方源码、应用补丁并放入 `augment.py`，不依赖旧 reference 或旧 package。外部 clean 数据通过生成的 `data-view/` 接入，因此 episode 清单及原始数据哈希不需要改写。干扰物库路径由 `DISTRACTOR_LIBRARY` 显式配置；程序生成纹理不需要 seen/unseen 纹理目录。V2b 保留 `NOT_FOR_SUBMISSION` 标记。

在已有准备目录上执行回归测试（使用训练环境 Python 和所需 FFmpeg 动态库）：

```bash
export AUG_SOURCE=/absolute/run/source
export AUG_ORIGINAL_SOURCE="$PWD/Competition/Code/lingbot-vla-v2"
export LINGBOT_ROOT=/absolute/run/data-view
export PYTHONPATH="$AUG_SOURCE"
python Augmentation/test_augmentation.py
```

如需重新构建库，以下命令读取全部 clean 原始 HDF5 并校验哈希；输出必须是全新目录：

```bash
python Augmentation/build_distractors.py \
  --root "$LINGBOT_ROOT" --source "$AUG_SOURCE" \
  --output /absolute/new-clean-distractors
```

实际训练资产与路径设置见 [Training/README.md](../Training/README.md)。历史算法来源及原始提取哈希见 `Training/provenance.json`；本轮测试证据见 `Results/smoke/`。

## V4 遮挡块（Cutout / Random Erasing）

> 本仓库的 V4 **只指这里的像素遮挡块**。`H-river/Lingbot_Challenge_Training` 仓库里也有 V4/V5，那是程序生成的干扰物，属于规则禁止的"插入物体"（§2.1.2），不搬进本仓库，两者无关。

配置为 [finetune_v4_occlusion.yaml](../Training/configs/finetune_v4_occlusion.yaml)：保留 V2b 的颜色与几何变换，关闭纹理和干扰物，加入遮挡块。⚠️ 偏置放置尚待主办方确认，见 [PENDING_ORGANIZER_CONFIRMATION](../Training/configs/finetune_v4_occlusion.PENDING_ORGANIZER_CONFIRMATION)。该配置**尚未训练或评测**。预览图见 [Results/augmentation/v4-occlusion-20261020](../Results/augmentation/v4-occlusion-20261020/)。

### 做法

- 每个相机用独立随机流 `sample_rng(seed, epoch, index, 'occlusion:<camera>')` 做伯努利判定，命中时放 `count` 个块。
- 块的形状为矩形、椭圆/圆或圆角矩形，可旋转。块内是 R=G=B 的单一深色，或逐像素均匀随机噪声（每通道 0–255）。不做明暗、高光、阴影或纹理叠加，边缘只有 1 px 覆盖率抗锯齿（4×4 超采样；`cv2.LINE_AA` 会糊约 2 px，故不用）。
- 面积按画面比例取样，整块留在画面内。
- 位置默认在整幅画面内均匀随机，可以盖住桌面、墙、机械臂和目标物体。不用桌面 mask，不调用 `episode_colors`、`region_mask`，不刻意靠近或避开物体。
- 遮挡在几何与颜色变换之后最后施加，填充值不会再被扰动。
- 只作用于学生图像。教师图像（深度/视频蒸馏输入）不遮挡。当前帧与未来帧使用同一组块，噪声也相同。
- 相机键名前缀适配分支会递归调用 `apply_pair`，遮挡只在内层施加一次。
- `policy_eval` 下 `aug_context` 被置空，完全不生效。labels、state、prompt 不受影响。
- 不消耗 `self.rng`。闲置手判定使用独立流 `occlusion:idle`，所以颜色、几何、纹理、干扰物、指令抽取的判定与不加遮挡时完全相同。

| 参数 | V4 值 | 含义与合法范围 |
| --- | --- | --- |
| `p` | 0.5 | 每相机独立的出现概率，[0,1] |
| `cameras` | 三相机 | 仅 `camera_top`、`camera_wrist_left`、`camera_wrist_right`，不重复 |
| `count` | [1, 3] | 每个命中相机的块数，整数，1–16 |
| `area` | [0.02, 0.10] | 单块面积占画面比例，[0.0001, 0.5] |
| `aspect` | [0.5, 2.0] | 宽高比，对数均匀取样，[0.1, 10] |
| `shapes` | rect / ellipse / rounded_rect | 圆角半径为短边一半的 20–50% |
| `rotation_deg` | 15 | 在 ±15° 内均匀取样，[0, 90] |
| `fill.mode_p` | dark 0.7 / noise 0.3 | 各项在 [0,1] 内，且和为 1 |
| `fill.dark_value` | [0, 60] | 深色灰度值，整数，0–255 |
| `bias.idle_focus_p` | 0.3 ⚠️ | 动作块中恰好一只手静止时的触发概率 |
| `bias.gripper_front_p` | 0.3 ⚠️ | 腕部相机把块放到夹爪前方的概率 |
| `bias.head_region_y` | [0.3, 1.0] | 闲置手偏置时，头部画面块中心的 y 范围 |
| `bias.wrist_front_region` | [0.30, 0.15, 0.95, 0.85] | 夹爪前方区域（归一化 x0, y0, x1, y1），依据见下 |

以下情况在构造 `SampleAugment` 时报 `ValueError`：未知键、未知形状、区间顺序错误、范围或概率越界、`mode_p` 和不为 1。缺省 `occlusion` 键或 `p: 0` 时完全不生效；缺省 `bias` 时没有偏置。

### 偏置放置（⚠️ 待主办方确认）

- **闲置手**：沿用 `detect_idle_arm`，由 `observe_actions` 给出 `idle_arm`。现在 `occlusion.bias.idle_focus_p > 0` 时也会计算 `idle_arm`，V2b 原有触发条件不变。恰好一只手静止时，以 `idle_focus_p` 的概率触发：
  - 头部画面的块中心放在该手那一半（左手对应画面左半，与 V2b 约定一致，已在真实帧上核对），y 落在 `head_region_y` 内；
  - 该手腕部画面的块中心放在 `wrist_front_region` 内；
  - 另一只手的腕部画面不加任何偏置，只按 `p` 做普通随机遮挡。
- **夹爪前方**：未触发闲置手偏置时，每个腕部相机以 `gripper_front_p` 的概率把块中心放在 `wrist_front_region` 内。
- 偏置**只移动块中心**。块是否出现、块数、形状、大小、填充只由 `p` 和各相机的随机流决定，偏置开关前后完全相同（有测试覆盖）。因此遮挡总量不变，"有偏置 vs 无偏置"是纯放置对照。如果主办方不允许偏置，把两个概率设为 0，即退化为均匀 Cutout，出现率不变。

### `wrist_front_region` 的依据

建议值 `[0.15, 0.2, 0.85, 0.85]` 以画面中心为准，真实 clean 腕部帧不支持这一点：

- 可见指尖固定在画面底部 x≈0.25–0.34、y≥0.91，任务物体（锤柄、铃按钮）出现在中心偏右。
- 统计 4 条 episode 中 286 帧有物体可见的腕部画面，物体像素质心 x 的 p5/p50/p95 = 0.62/0.71/0.90，y = 0.21/0.53/0.69。
- 建议框只覆盖 70.6% 的质心。`[0.30, 0.15, 0.95, 0.85]` 面积相同（0.455），覆盖 100%，并且仍排除底部指尖带，故采用。
- 左右腕部相机布局相同，不做镜像。

统计方法与对照图见 [预览目录](../Results/augmentation/v4-occlusion-20261020/)。这只是 2 个任务的本地 smoke episode（不是 release 数据），正式训练前应在 release 腕部帧上复核。`head_region_y` 保持建议值：4 组头部帧中任务物体都在 y≥0.3 的桌面区域内（目视核对）。

### 合规依据

依据天池解读帖 2026-10-19 22:22:49 修改版。本次重新抓取的 originalBody SHA256 为 `f3fd0e76…`，与 `Competition/Rules/simulation-rules.source.json` 一致。

- §2.1.1 白名单明确列有"随机遮挡（Cutout / Random Erasing）"，总原则是"仅在像素层面叠加退化……允许'让模型看不清'"。
- V4 只叠加纯色或噪声块，不合成或替换场景内容，不触碰 §2.1.2 黑名单（背景纹理替换、Copy-Paste、插入/删除/替换物体、重光照、生成模型编辑）。按 §2.1.3 判据一，增强后的图像可视为"同一场景之更差拍摄"。
- ⚠️ 尚未确认的部分：偏置放置会依据演示自身的动作块（release 数据的纯函数，零环境调用）和固定的腕部区域来选择块的位置。解读帖没有直接讨论"按动作或夹爪位置选择遮挡位置"，因此标为待确认。

### instruction_swap 核对

V4 保持 V2b 的 `instruction_swap.enabled: true`。

- §2.1 表格明确允许"seen 池内指令替换"，§3.1 也说明替换"不新增配对"。
- 实现从该 episode release 指令 JSON 的 `seen` 列表中抽取。`seen_index` 拒绝含 `seen` 以外键的 JSON，unseen 指令不会进入训练。

⚠️ 有疑问、需一并向主办方确认的地方：

1. §2.1.3 判据二把"语言指令"列为场景状态参数，字面上与 §2.1 的允许条目存在张力；
2. §3.4 指标③那一行缺少通过标准，"重新标注、重新组合"的边界不清；
3. 实现抽取的是 episode 级 `seen` 列表（属于本任务 seen 池的子集），并且可能抽回原指令，而原文写的是"其它指令"。

这些疑问不影响遮挡块本身。

### 起点、步数与准备

起点与步数照搬 V2b：原始 baseline 8000 → 16000，`scheduler_steps` 保持 50000。⚠️ 待确认。

准备命令为 `bash Training/launch.sh --profile finetune_v4_occlusion --run-dir <新目录>`。`RESUME_CHECKPOINT` 须指向完整的 8000 DCP，不需要 `DISTRACTOR_LIBRARY`。`prepare.py` 会把待确认标记复制到运行目录，文件名为 `PENDING_ORGANIZER_CONFIRMATION`。

与 V2b 配置相比，按要求改动的是 `texture.p: 0`、`distractor.p: 0` 和新增的 `occlusion`。另外有两项是必须的：

- `distractor.idle_focus_p: 0`：V2b 路径检测到闲置手时，即使 `p: 0` 也会贴干扰物；
- 删除 `distractor.library_dir`：否则 `prepare.py` 展开模板时必须提供 `DISTRACTOR_LIBRARY`。

`integration.patch` 没有改动：遮挡在 `apply_pair` 内部完成，现有接入点（`observe_actions`、`apply_pair`、`policy_eval` 置空）已经足够。

### 已知局限

- 遮挡块能否削弱"夹爪前有非白色物体 → 动作"这类 shortcut 尚未验证，需要训练后用评测确认。
- 均匀 Cutout 也可能遮住完成任务所需的关键物体，对成功率的影响未知。
- `wrist_front_region` 只基于 2 个任务的本地帧确定。

### 测试结果（2026-10-20）

本机 ROG 上运行，使用独立 venv：Python 3.12.3、torch 2.8.0+cpu，其余依赖按官方 requirements 固定版本，lerobot 为 0.4.1（`--no-deps` 安装）。未改动任何共享或已有 conda 环境。按上文命令运行 `test_augmentation.py`（`AUG_SOURCE` 为按 `prepare.py` 步骤组装的源码树）：

- 共 34 项，33 项通过。
- `test_all_2500` 未运行：本机没有 `data-view`，`LINGBOT_ROOT` 未设置，报 `KeyError`。需要在有 clean 数据的节点上补跑。

新增 8 项 V4 测试：

| 测试 | 内容 |
| --- | --- |
| 逐位回归 | 与 `main`（`a03df8e`，固定 commit）旧版 `augment.py` 比较 V1、V1 默认概率、V2（mask 纹理 + v1 干扰物）、finetune_v2b（含闲置手和前缀键）；学生、教师、未来帧、指令抽取和随机状态全部相同 |
| 填充 / 形状 / 面积 | 纯色或噪声填充、形状、面积范围、≤1 px 抗锯齿、旋转范围、块数 |
| 学生 / 教师 / 时序 | 教师不变，前后帧一致，不调用 `episode_colors`、`region_mask` 和干扰物库 |
| policy_eval 与标签 | `policy_eval` 无效；labels、state、prompt、深度教师不变 |
| 随机数隔离 | 加遮挡前后各判定相同，遮挡是纯后处理 |
| 偏置区域 | 闲置左/右手、无偏置、仅夹爪前方，以及"偏置只移动" |
| 非法配置 | 30 种非法配置报错 |
| 配置差异 | V4 与 V2b 配置的差异集合 |

另外在副本上故意注入 11 种错误（消耗 `self.rng`、遮挡教师、前后帧块不同、左右半边颠倒、活动手腕被偏置、填充值偏移、改用 `LINE_AA`、偏置改变出现率、V4 不计算闲置手、取消形状校验等），每一种都被至少一项测试捕获。
