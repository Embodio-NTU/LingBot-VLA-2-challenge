# 当前 augmentation

保留当前 V2b 部署算法：`d148a77a7b72c179c7503d3aa8719b603a009c20` 加相机键名前缀适配。正式参数在 [finetune_v2b.yaml](../Training/configs/finetune_v2b.yaml)。包含 procedural overlay、三相机干扰物、基于归一化动作的闲置手臂检测，teacher 仅做相同几何变换。新增 V4 遮挡块与像素级退化见[下节](#v4-遮挡块cutout--random-erasing)，V4b 全局纹理叠加（⚠️ 待确认，不得提交）见[V4b 一节](#v4b-全局纹理叠加待主办方确认不得提交)；没有 `occlusion`、`photometric` 键、也不用 `texture.mode: global` 的配置（V1/V2/V2b）输出逐位不变。

| 文件 | 用途 |
| --- | --- |
| `augment.py` | 当前增强实现，保留部署版本的兼容分支 |
| `integration.patch` | 对固定官方源码的六文件接入补丁（V4 未改动） |
| `build_distractors.py` | 从 SHA256 校验的 clean 轨迹首帧构建干扰物库 |
| `test_augmentation.py` | 45 项 CPU 回归（含 14 项 V4、5 项 V4b），包括 2500 条轨迹映射、动作标签及 teacher 一致性 |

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

配置为 [finetune_v4_occlusion.yaml](../Training/configs/finetune_v4_occlusion.yaml)：保留 V2b 的颜色与几何变换，关闭纹理和干扰物，加入色温、轻微运动模糊、JPEG 压缩伪影三项[像素级退化](#像素级退化色温轻微运动模糊jpeg-压缩伪影)和遮挡块。⚠️ 偏置放置尚待主办方确认，见 [PENDING_ORGANIZER_CONFIRMATION](../Training/configs/finetune_v4_occlusion.PENDING_ORGANIZER_CONFIRMATION)。该配置**尚未训练或评测**。预览图见 [Results/augmentation/v4-occlusion-20261020](../Results/augmentation/v4-occlusion-20261020/)。

### 做法

- 每个相机用独立随机流 `sample_rng(seed, epoch, index, 'occlusion:<camera>')` 做伯努利判定，命中时放 `count` 个块。
- 块的形状为矩形、椭圆/圆或圆角矩形，可旋转。块内是 R=G=B 的单一深色，或逐像素均匀随机噪声（每通道 0–255）。不做明暗、高光、阴影或纹理叠加，边缘只有 1 px 覆盖率抗锯齿（4×4 超采样；`cv2.LINE_AA` 会糊约 2 px，故不用）。
- 面积按画面比例取样，整块留在画面内。
- 位置默认在整幅画面内均匀随机，可以盖住桌面、墙、机械臂和目标物体。不用桌面 mask，不调用 `episode_colors`、`region_mask`，不刻意靠近或避开物体。
- 遮挡在几何、颜色和像素级退化之后最后施加，填充值不会再被扰动。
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

### 像素级退化（色温、轻微运动模糊、JPEG 压缩伪影）

三项分别对应 §2.1.1 白名单的"亮度、对比度、饱和度、**色温**等色彩抖动""高斯模糊、**轻微运动模糊**""**JPEG 压缩伪影**"，不在待确认范围内。

管线顺序：几何 → 现有 color → 色温 → 运动模糊 → JPEG → 遮挡块。遮挡块保持最后，所以块内填充值精确不变（有测试覆盖）。

| 参数 | V4 值 | 做法与合法范围 |
| --- | --- | --- |
| `temperature.p` / `shift` | 0.3 / [-0.15, 0.15] | 在区间内均匀取 t：R 乘 (1+t)，B 乘 (1-t)，G 不变；取整后截断到 0–255。t>0 偏暖。`shift` 须在 [-0.5, 0.5] 内 |
| `motion_blur.p` / `length` / `angle_deg` | 0.15 / [3, 7] / [0, 180] | 长度取整数，以 320 px 宽为基准，按实际宽度缩放后四舍五入为抽头数。线性核：抽头间隔 1 px、过中心，按角度双线性分配权重，归一化到和为 1；`cv2.filter2D`，边界 `REFLECT_101`。`length` 为 1–15 的整数（上限保证是"轻微"），角度在 [0, 180] 内 |
| `jpeg.p` / `quality` | 0.3 / [40, 90] | 质量取整数，RGB→BGR 后 `cv2.imencode('.jpg')`，`imdecode` 后再转回 RGB。`quality` 为 1–100 的整数 |

- 随机数用独立流 `sample_rng(seed, epoch, index, 'photometric')`，不消耗 `self.rng`，也不碰遮挡块的 `occlusion:*` 流。三项不论是否触发都按固定顺序抽取参数，所以改动其中一项的 `p` 不会改变另外两项的参数。
- 每个样本只有一套参数，三个相机、当前帧和未来帧都相同，与现有 color 的做法一致。
- 只作用于学生图像，教师仍只做几何变换。`policy_eval` 下 `aug_context` 被置空，完全不生效。labels、state、prompt 不受影响。相机键名前缀分支只在内层施加一次。
- 配置里没有 `photometric`、为 `{}` 或三项 `p` 都为 0 时完全不执行，V1/V2/V2b/finetune_v2b 和只有遮挡块的 V4 逐位不变。列出的每一项必须写明 `p`。未知键（例如 `flare`）、越界、区间顺序错误都会在构造 `SampleAugment` 时报 `ValueError`。
- 在 320×240 图像上，三项全部触发时一张图约 1.2 ms（本机 CPU）。
- 亮度范围保持现有的 0.75–1.1，未改动。

**没有加入的效果**：炫光、镜头光晕、光照重绘等不在 §2.1.1 白名单内。其中"重光照：改变光源位置、重新渲染阴影"属于 §2.1.2 黑名单，炫光和光晕则处于灰区，因此都不加。

预览中看到的情况（[预览目录](../Results/augmentation/v4-occlusion-20261020/)）：

- 色温 ±0.15 在近白背景上会带出明显的偏蓝或偏桃色。R 或 B 在 255 处饱和，所以近白区域主要表现为另一通道下降。
- 物体颜色也会跟着偏移：click_bell ep1 的蓝色铃在 t=+0.15 时偏向银灰色。如果某些指令依赖物体颜色，这一点值得留意。
- 7 px 运动模糊在 320 px 宽的画面上清晰可见；JPEG q40 在放大图里有块效应和振铃，q90 与原图几乎看不出差别。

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

- 遮挡块能否削弱"夹爪前有非白色物体 → 动作"这类 shortcut 尚未验证，需要训练后用评测确认。像素级退化对成功率的影响同样未验证。
- 均匀 Cutout 也可能遮住完成任务所需的关键物体，对成功率的影响未知。
- `wrist_front_region` 只基于 2 个任务的本地帧确定。

### 测试结果（2026-10-20）

本机 ROG 上运行，使用独立 venv：Python 3.12.3、torch 2.8.0+cpu，其余依赖按官方 requirements 固定版本，lerobot 为 0.4.1（`--no-deps` 安装）。未改动任何共享或已有 conda 环境。按上文命令运行 `test_augmentation.py`（`AUG_SOURCE` 为按 `prepare.py` 步骤组装的源码树）：

- 加入像素级退化时共 40 项，39 项通过；加入 V4b 后共 45 项，44 项通过（见 V4b 一节）。
- `test_all_2500` 未运行：本机没有 `data-view`，`LINGBOT_ROOT` 未设置，报 `KeyError`。需要在有 clean 数据的节点上补跑。

新增 14 项 V4 测试，其中 8 项遮挡块、6 项像素级退化：

| 测试 | 内容 |
| --- | --- |
| 逐位回归 | 与 `main`（`a03df8e`，固定 commit）旧版 `augment.py` 比较 V1、V1 默认概率、V2（mask 纹理 + v1 干扰物）、finetune_v2b（含闲置手和前缀键），以及 `photometric` 三项 `p` 为 0 或为 `{}` 的配置；另与 `539b284`（只有遮挡块的 V4）比较去掉 `photometric` 的 V4 配置。学生、教师、未来帧、指令抽取和随机状态全部相同 |
| 填充 / 形状 / 面积 | 纯色或噪声填充、形状、面积范围、≤1 px 抗锯齿、旋转范围、块数 |
| 学生 / 教师 / 时序 | 教师不变，前后帧一致，不调用 `episode_colors`、`region_mask` 和干扰物库 |
| policy_eval 与标签 | `policy_eval` 无效；labels、state、prompt、深度教师不变 |
| 随机数隔离 | 加遮挡前后各判定相同，遮挡是纯后处理 |
| 偏置区域 | 闲置左/右手、无偏置、仅夹爪前方，以及"偏置只移动" |
| 非法配置 | 30 种非法配置报错 |
| 配置差异 | V4 与 V2b 配置的差异集合（含 `photometric` 取值、亮度范围不变） |
| 色温 | 灰色输入的 R/B 比随 t 变化、G 不变；渐变图上截断到 0–255 而不回绕；抽样范围与触发率 |
| 运动模糊 | 核和为 1、居中、沿角度方向、长度符合抽头数；0°/90° 精确为一行/一列；按宽度缩放；抽样范围；同一样本两次运行及 0/2 个 DataLoader worker 逐位相同 |
| JPEG | 质量范围与触发率；形状、dtype 不变；颜色通道顺序正确（纯红仍为红，R 通道纹理比 B 通道保留得多）；q40 失真大于 q90；逐位可复现 |
| 顺序 / 时序 / policy_eval | 用基本操作逐步复算"几何 → color → 色温 → 模糊 → JPEG → 遮挡"并逐位比较，V1 与 V4 两条路径都覆盖；教师只做几何；前后帧一致；前缀键只施加一次；深色块填充值精确；`policy_eval` 无效，labels/state/prompt 不变 |
| 随机数隔离 | 开关 `photometric` 不影响 geom、color、noise、干扰物、闲置手、遮挡块和指令抽取；固定使用 `photometric` 流；改一项 `p` 不改变其他项参数 |
| 非法配置 | 24 种非法配置报错，`None`/`{}`/全 0 视为关闭 |

另外在副本上故意注入 11 种错误（消耗 `self.rng`、遮挡教师、前后帧块不同、左右半边颠倒、活动手腕被偏置、填充值偏移、改用 `LINE_AA`、偏置改变出现率、V4 不计算闲置手、取消形状校验等），每一种都被至少一项测试捕获。

像素级退化另注入 22 种错误（消耗 `self.rng`、复用遮挡流、JPEG 与模糊顺序颠倒、放到遮挡之后、教师也退化、未来帧不退化、每相机不同参数、R/B 颠倒、G 被缩放、回绕不截断、JPEG 不转或只单向转 BGR、核不归一化、不按宽度缩放、忽略角度、按是否触发决定抽取、全 0 不返回 None、`p` 可省略、长度上限放开、接受未知操作、不检查质量范围、前缀分支退化两次），全部被捕获。

## V4b 全局纹理叠加（待主办方确认，不得提交）

> **不得提交。** 规则解读帖 §2.1.2 禁止背景纹理替换（含风格迁移），全局叠加可能被判为其中之一。在主办方书面确认允许之前，V4b 的 run 及其衍生模型都不得提交；如果确认不允许，直接用 V4。见 [finetune_v4b_global_texture.NOT_FOR_SUBMISSION](../Training/configs/finetune_v4b_global_texture.NOT_FOR_SUBMISSION)。

配置为 [finetune_v4b_global_texture.yaml](../Training/configs/finetune_v4b_global_texture.yaml)，与 V4 只在 `data.aug.texture` 段不同；V4 保持 `texture.p: 0`。V4b 同时继承 V4 待确认的偏置放置和 8000→16000。该配置**尚未训练或评测**。预览见 [Results/augmentation/v4b-global-texture-20261020](../Results/augmentation/v4b-global-texture-20261020/)。

### 做法

- 新增 `texture.mode: global`：每个相机只用一张纹理，覆盖整幅画面。不画墙/桌分割线，不区分前景和背景，物体和机械臂也一起叠加。
- 公式沿用 `overlay_texture`：out = (1−a)·img + a·tex·lum。lum 是图像自身亮度除以全图均值，用来保留明暗和边缘。
- 三个相机各自独立抽一张纹理和一个 alpha，当前帧和未来帧共用同一套。
- 管线位置与 V2b overlay 相同：纹理 → 几何 → color → photometric → 遮挡块。
- 只作用于学生图像，教师仍只做几何变换。`policy_eval` 下不生效，labels、state、prompt 不受影响，相机键名前缀分支只施加一次。
- `global` 模式总是走 V2b 路径（`v2b_enabled()` 把它算在内），所以不依赖干扰物的 `placement` 设置；不读 HDF5，不估计墙/桌颜色。
- 现有的 `mask` 和 `overlay` 两种模式完全不动。没有 `mode: global` 的配置（V1、V2、V2b、finetune_v2b、V4）逐位不变，有测试覆盖。

| 参数 | V4b 值 | 含义与合法范围 |
| --- | --- | --- |
| `texture.p` | 0.3 | 开关兼触发概率，每个样本一次伯努利判定；V4 为 0 |
| `texture.mode` | `global` | 新增模式；`mask`、`overlay` 不变 |
| `texture.source` | `procedural_v2` | `global` 只接受 `procedural` 或 `procedural_v2`，不接受任何读图片目录的来源 |
| `texture.alpha` | [0.1, 0.3] | 每相机均匀取样，须在 [0, 1] 内且递增。比 V2b overlay 的 [0.2, 0.5] 弱 |
| `texture.global_ack` | `PENDING_ORGANIZER_CONFIRMATION` | `mode: global` 且 `p > 0` 时必须一字不差地写上，否则报错 |

### 开关与 ack 机制

- `texture.p` 就是开关：V4 为 0，V4b 为 0.3。
- 防误开：`mode: global` 且 `p > 0`（`p` 缺省时按 0.3 算）时，若没有 `texture.global_ack: PENDING_ORGANIZER_CONFIRMATION`，构造 `SampleAugment` 时报 `ValueError`，错误信息写明可能触碰 §2.1.2、不得提交。`p: 0` 时不需要 ack。
- 任务说明里同时出现 `global_requires_confirmation_ack` 和 `global_ack` 两个名字，这里按配置一节的写法只实现一个字段 `global_ack`。
- `prepare.py` 为 V4b 运行目录复制 `NOT_FOR_SUBMISSION` 和继承自 V4 的 `PENDING_ORGANIZER_CONFIRMATION` 两个标记。

### 随机数

- 是否叠加仍是现有的 `rng.random() < texture.p`，从 `self.rng` 抽取。这一次抽取在 V4（p=0）和 V4b 中都会发生，只是结果不同。
- 纹理内容和 alpha **没有**从 `self.rng` 抽取，而是用每相机独立的流 `sample_rng(seed, epoch, index, 'global_texture:<camera>')`。原因：`integration.patch` 在构造之后还会从 `self.rng` 抽取 seen 池内的替换指令。如果纹理从 `self.rng` 抽取，触发纹理的样本会换到另一条指令，V4 与 V4b 就不再逐样本对齐。
- 结果：同一个样本上，V4 与 V4b 的 geom、color、噪声、photometric、遮挡块、闲置手和指令抽取全部相同（有测试覆盖）。没触发纹理的样本两者逐位相同。

### 纹理来源 `procedural_v2`

共 15 个家族，均匀抽取：

- **现有的 8 种**：与 `procedural` 同一段代码（条纹、波纹、细点、网格、棋盘、Perlin、色块等），仍按原方式旋转、缩放、平铺。外观和 V2b 一样，颜色偏饱和，平铺接缝可见。
- **新增 7 种**：手工设计，外观接近常见的桌面和墙面材质：
  - 木纹：年轮加顺纹细纹，1–4 块木板并带板缝；
  - 大理石纹：方向性的湍流细脉；
  - 瓷砖：2–8 格，纯色或棋盘，带缝；
  - 织物：平纹或斜纹编织；
  - 水磨石或细斑点；
  - 拉丝金属；
  - 低噪声纯色。

  新家族整幅生成、不平铺（它们不是无缝的），只做 90° 旋转。

颜色范围是手工设定的木色、灰色、米色、浅色和几种低饱和织物色、碎石色（`augment.py` 中的 `LIGHT`、`GREY`、`BEIGE`、`WOOD`、`FABRIC`、`CHIPS`），不拟合任何数据集的统计量。

`procedural_v2` 是纯程序生成：不读 seen 或 unseen 纹理目录，不打开任何图片（测试中 mock 了 `texture_files`、`oracle_unseen_files`、`read_texture`、`read_oracle_texture` 和 `Image.open`）。`safe_path` 和 unseen 的拒绝逻辑不变，现有的 `robotwin_seen` 选项不动，V4b 不用它。

### 与 V2b overlay 的区别

| | V2b overlay | V4b global |
| --- | --- | --- |
| 纹理数 | 墙、桌各一张 | 每个相机一张 |
| 分割线 | 有：头部 y 0.05–0.35，腕部 30% 概率有，带倾斜和羽化 | 无，整幅画面同一张 |
| alpha | 0.2–0.5（每相机） | 0.1–0.3（每相机） |
| 纹理来源 | `procedural`（8 种） | `procedural_v2`（同样的 8 种 + 7 种材质） |
| 随机数 | 纹理从 `self.rng` 抽取 | 只有开关从 `self.rng` 抽取，纹理和 alpha 用每相机独立流 |
| 干扰物 | 有 | 无（与 V4 相同，`distractor.p: 0`） |

### 预览中看到的情况

- alpha 0.1–0.3 下，新材质家族多为淡淡的木纹、瓷砖格、水磨石斑点或拉丝。旧的 8 种会给整幅画面带来明显的紫、粉、绿等色调。
- 物体和机械臂也被叠加，例如蓝色铃上能看到水磨石斑点。暗处（黑色机械臂、遮挡块以外的阴影）因为乘了 lum，变化很小。
- 按训练概率抽样的 16 个样本中有 4 个触发纹理，没触发的与 V4 逐位相同。

### 测试（2026-10-20）

新增 5 项，全部通过：

| 测试 | 内容 |
| --- | --- |
| 逐位回归 | 与 `3985627`（加入 V4b 之前）比较 V1、V1 默认概率、V2、V2b overlay 夹具（含 v2b 干扰物）、finetune_v2b、finetune_v4_occlusion，含前缀键；学生、教师、未来帧、指令抽取、随机状态全部相同 |
| global 模式 | 输出逐位等于单张纹理公式；用两张不同的替身纹理验证每相机只取一次、上下两半同一张；超过 90% 的像素（含物体区域）被改变；前后帧一致；教师不变；完整顺序"纹理 → 几何 → color → photometric → 遮挡"逐位复算；前缀键只施加一次；无 v2b 干扰物配置时同样生效；`policy_eval` 无效，labels/state/prompt 不变 |
| ack 与纹理目录 | 缺 ack、ack 拼写不对、`p` 缺省、`robotwin_seen`/ORACLE 来源、alpha 越界或颠倒都报错；`p: 0` 不需要 ack；`procedural_v2` 不调用任何读纹理或图片的函数；15 个家族都会被抽到；生成可复现；unseen 拒绝不变 |
| V4 与 V4b 对齐 | 36 个样本，V4b 原配置与强制 p=1 两种：纹理以外的判定和参数全部相同，教师相同，未触发时学生逐位相同 |
| 配置差异 | V4b 与 V4 只在 `data.aug.texture` 段不同；texture 段取值；`NOT_FOR_SUBMISSION` 内容；`prepare.py` profile 与标记；不需要 `DISTRACTOR_LIBRARY` |

另外注入 12 种错误，其中 11 种被捕获。未捕获的一种是"`procedural_v2` 旧家族分支多消耗一次随机数"：不违反任何要求（V2b 的 `procedural` 路径由逐位回归保证不变），只是改变了 V4b 自己的抽样序列。

全量共 45 项，44 项通过；`test_all_2500` 未运行（本机没有 `data-view`，`LINGBOT_ROOT` 未设置）。

### 已知局限

- 是否合规完全取决于主办方答复；在此之前只能作为对照实验。
- 旧的 8 种程序纹理颜色饱和、有平铺接缝，与真实桌面材质差别较大；如需更接近材质，可以只用新增的 7 种（尚未实现开关）。
- 对成功率的影响未验证。
