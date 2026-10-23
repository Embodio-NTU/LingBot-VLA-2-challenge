# PrismWAM S1 teacher depth 逐视角公制尺度标定

2026-10-24。承接 [step900 退化诊断](prismwam_s1_regression_diagnosis.md) 第 2、6 节：teacher depth（MoGe-2 → LingBot-Depth MDM，1200 tokens）相对几何正确、绝对尺度错误，导致 1.5 m 截断与训练/评测深度分布不一致。本文记录标定方案、GT 离线验证结果、release 上的零真值几何核对，以及接入 S1 训练数据的方式。

**合规边界**：标定的输入只有 clean release 每帧自带的 `intrinsic_cv`/`extrinsic_cv`/`cam2world_gl`、由 RGB 推出的 teacher depth，以及官方仿真源码中桌面/墙面的固定几何常数。RoboTwin 渲染帧及其 GT depth **只用于离线评分**，标定代码读取 `gt_depth_m` 会直接报错；渲染帧不进入任何训练流程，训练数据仍只有 clean release。

## 1. 关键发现：尺度是逐帧漂移的，不是逐相机常数

在 10 个任务 87 帧 × 4 相机共 348 个渲染视角上，用 GT 求出的每视角最优单尺度（oracle）分布：

| 相机 | oracle 尺度中位 | 范围 |
| --- | --- | --- |
| head | 0.688 | 0.352 – 1.275 |
| left wrist | 0.356 | 0.081 – 0.695 |
| right wrist | 0.273 | 0.090 – 0.922 |
| front | 0.676 | 0.215 – 1.062 |

静止的 head 相机在同一 episode 内也会跳变（如 stack_blocks_two 由 ≈1.0 跳到 ≈0.6，机械臂进入视野时 MoGe 重新估尺度）。因此诊断文档 6.1 设想的"每相机单尺度"不够：上一轮用多视角三角化/稠密一致性求出的每相机常数（`pool4`）把 abs-rel 从 0.94 降到 0.29，远未达到 oracle 上限。**必须逐视角标定。**

## 2. 方法：桌面/墙面平面众数，取最小的显著峰

对单个视角，teacher 未缩放点在世界系中的偏移为 D=R^T·d·K^-1[u,v,1]，相机中心 C 来自 release 外参。要让该点落在平面 n·X=c 上，所需尺度为 s=(c−n·C)/(n·D)。平面上的像素给出一致的 s，其他像素是散开的；只保留缩放后落在平面足迹内的像素，对 log s 做核密度估计并取峰。

- 桌面：顶面 z=0.74 m（place_dual_shoes 为 0.64 m），1.2×0.7 m，dump_bin_bigbin/put_bottles_dustbin 中心偏移 x=+0.3；与现有 `s1_calibration.table_geometry` 一致，clean 配置 `random_table_height=0`。
- 墙面：前表面 y=0.40 m（`_base_task.create_table_and_wall` 中墙盒中心 y=1.0、半厚 0.6）。
- **只拟合尺度，不拟合偏移**：诊断 2.1 已证明 scale+offset 在桌面小块上病态。
- **取最小的显著峰**（密度 ≥ 最高峰 0.5 倍的峰中尺度最小者）：桌面足迹内其他水平面（物体顶面）都高于桌面，墙面足迹内可见的东西都在墙前，所以伪平面求出的尺度一定**偏大**。这一规则修掉了"大物体顶面压过桌面"的失败模式（如 place_dual_shoes 右腕看到鞋盒顶面）。
- 两个平面都拟合时取支持度大者；支持度 < 4% 视为无拟合。

实现：`PrismWAMPort/s1_calibration.py::fit_view_scale`（方法名 `plane_mode_smallest_v1`，参数固化在 `VIEW_SCALE_SETTINGS`）。CV/GL 约定与旋转正交性复用 `table_projection` 的检查。

## 3. GT 离线验证（仅评分）

渲染：官方评测仿真、demo_clean、沿专家轨迹每 episode 取 5–12 帧，4 相机，保存 release 同名字段及 GT depth（仅评分）。teacher 与 S1 训练配方逐字节一致（权重 SHA256 校验 `recipe_match=true`）。评分口径与诊断文档一致：`clamp(0,1.5)/1.5*2−1` 的 VAE 输入空间 RMS，mosaic 权重 head 2/3、每个 wrist 1/6；"饱和"指 VAE 空间 ≥0.999。

### 3.1 开发集（10 任务，348 视角；用于选择规则）

| 标定 | abs-rel 中位 | mosaic VAE RMS | mosaic 饱和率 |
| --- | --- | --- | --- |
| 原始 teacher | 0.940 | 0.566 | 17.4% |
| 每相机常数（多视角三角化 + 稠密一致性，pool4） | 0.291 | 0.233 | 0.46% |
| 逐视角平面，取最高峰 | 0.0283 | 0.1087 | 0.46% |
| 逐视角平面 + 跨视角一致性融合 | 0.031 | 0.108 | 0.48–0.54% |
| 逐视角平面 + 模糊时回退相机中位数 | 0.0283–0.0286 | 0.104–0.109 | 0.28–0.33% |
| **逐视角平面，取最小显著峰（采用）** | **0.0283** | **0.0978** | **0.27%** |
| GT oracle 每视角单尺度（上限，非可用方法） | 0.0384 | 0.0718 | 0.06% |
| GT 本身 | — | — | 0.17% |

两个负结果：跨视角一致性扫描（把腕部点投到已标定的 head/front 深度里数一致像素）偏向大尺度，没有收益；模糊视角回退到相机中位数更差，因为这些视角的真实尺度离任何中位数都远。两者都未进入生产代码。

### 3.2 留出集（8 个未参与选规则的任务，304 视角，不同 seed）

dump_bin_bigbin、put_bottles_dustbin（桌面 xy 偏移）、hanging_mug、stack_bowls_three、turn_switch、place_phone_stand、place_object_basket、scan_object，seed 起点 200001。

| 标定 | abs-rel 中位 | mosaic VAE RMS | mosaic 饱和率 |
| --- | --- | --- | --- |
| 原始 teacher | 0.541 | 0.465 | 12.6% |
| **生产标定** | **0.0255** | **0.0818** | **0.13%** |
| GT oracle 上限 | 0.0376 | 0.0725 | 0.14% |
| GT 本身 | — | — | 0.32% |

留出集上饱和率已降到 GT 水平以下，VAE RMS 距 oracle 上限只差 0.009。诊断中最差的 place_object_basket（原 mosaic RMS 0.936）在留出集上为 0.079。生产实现与研究脚本在开发集上逐数值一致（0.0978 / 0.27%）。

### 3.3 剩余误差

主要来自 teacher **形状**本身坏掉的视角，单一尺度无法修复：open_microwave 左腕（微波炉占满视野）的 oracle 尺度对齐后 abs-rel 仍为 0.11–0.30，生产标定在这些视角仍会偏大，最多 5.7 倍。其次是 head 在 oracle 意义下约 70% 落在 ±10% 内，原因同样是 teacher 形状误差（oracle 后 abs-rel ≈0.1）。这类误差只能靠更好的 teacher 或逐像素修正，不在本轮范围内。

## 4. release 上的零真值几何核对

此前 `evidence/table_plane_provenance.json` 记录"无法确认 release 生成时的桌面高度"。桌面高度与墙面位置是两个独立常数；若 release 中桌面高度不是 0.74 m，同一视角的墙面尺度/桌面尺度之比会出现系统偏差（head 视距下 0.1 m 误差约对应 15%）。在 12 任务 × 2 episode × 6 帧的 release 样本（576 视角，无 GT）上与已知几何的渲染对照：

| 相机 | release 墙/桌尺度比中位 | 渲染对照 |
| --- | --- | --- |
| head | 1.090（IQR 0.986–1.231） | 1.078（0.992–1.146） |
| front | 1.013 | 0.974 |
| left | 1.023 | 1.040 |
| right | 1.373 | 1.102（对照中 IQR 已达 0.997–1.327） |

head/front/left 与对照一致，说明 release 的桌面高度与 0.74 m 一致。right 腕墙面拟合本身噪声大，偏差登记为待查项，不影响以桌面为主的标定。

同一样本上 teacher 超出 1.5 m 的像素比例（零真值验收量）：

| 相机 | 原始 | 逐视角标定后 |
| --- | --- | --- |
| head | 7.61% | 0.16% |
| left wrist | 24.5% | 0.67% |
| right wrist | 40.3% | 0.21% |
| mosaic 加权 | 15.9% | 0.25% |

## 5. 接入 S1

原始 teacher sidecar 不改动。新增每 episode 一个尺度 sidecar：

1. `calibrate_depth_sidecars.py --corpus <CLEAN_ROOT> --depth-root <DEPTH_ROOT> --out-root <SCALE_ROOT> --summary <SUMMARY.json> --workers N`
   对每个 `<task>/episodeN.pt` 读取 HDF5 的相机矩阵，写出 `<SCALE_ROOT>/<task>/episodeN.scale.pt`：`scale[3,F]`（head/left/right × sidecar 帧）、所用平面、支持度、方法与参数、`ground_truth_used=False`，并与 HDF5 和 depth sidecar 的 SHA256 绑定。原子发布、拒绝覆盖。无平面拟合的视角取同相机最近已拟合帧并标记为 −1。summary 汇报各相机标定前后 >1.5 m 像素比例，作为全量验收量。实测约 20 ms/视角（含解压），全 release 约 8 CPU 小时。
2. `build_s1_manifest.py ... --depth-scale-root <SCALE_ROOT>`：为每条记录写入 `depth_scale_path` 及其 SHA256，并校验其与 episode、depth sidecar 的绑定。
3. `CleanWindows` 读到 `depth_scale_path` 时校验种类、来源哈希、帧与相机顺序、数值有限为正，然后对 target depth 与 condition 一并乘以对应视角的尺度。raw sidecar 仍需批准的 raw recipe 才能加载；尺度 sidecar 是附加层。

单测：`test_s1.py` 新增两项——合成场景中大物体顶面压过桌面时最小峰规则仍取回真实尺度（最高峰规则会选错）；尺度 sidecar 写出→拒绝覆盖→manifest 加载→深度还原→错绑 depth sidecar 时拒绝加载。共 17 项全部通过。

## 6. 下一步

1. 在持有全量 1200-token 缓存的机器上运行 `calibrate_depth_sidecars.py`，检查 summary 中标定后 >1.5 m 比例（预期与第 4 节同量级）与回退视角数，再用 `--depth-scale-root` 重建 manifest。
2. 诊断文档 6.3 的三项不依赖标定、仍需完成：v 路加界、`flow_loss` 模态权重、对原版 Star 的锚点。标定解决的是分布不一致，不解决注入通路无界。
3. 待查：release 右腕墙/桌比偏差；open_microwave 一类形状坏视角的处理（候选：按支持度与峰比降权该视角的 depth loss，而非强行修尺度）。

## 7. 证据与复现

| 路径 | 内容 |
| --- | --- |
| `PrismWAMPort/evidence/depth_scale_20261024/score_summaries.json` | 第 3 节全部配置的评分汇总（含参数扫描） |
| `.../production_{dev10,heldout8}_views.csv`、`ORACLE_GT_ceiling_*_views.csv` | 逐视角尺度、oracle、比值、VAE RMS、饱和率 |
| `.../plane_agreement_release24.txt`、`plane_agreement_renders18_control.txt` | 第 4 节 |
| `.../inputs.json` | 渲染帧（任务、seed、帧数、任务配置哈希、帧文件哈希）与 release 样本（源 HDF5 哈希、帧号）；teacher 配方一致性 |
| `.../pool4_per_camera_calibration.json` | 每相机常数方案（A1–A4）的完整输出 |
| `PrismWAMPort/depth_scale_validation/` | 渲染、teacher、release 抽帧、研究版与生产版标定、评分及分析脚本，见该目录 README |
