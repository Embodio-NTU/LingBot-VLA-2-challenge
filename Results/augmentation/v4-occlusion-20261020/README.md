# V4 遮挡块预览与腕部区域核对（2026-10-20）

CPU 离线预览，**不是训练或评测结果**。算法与参数见 [Augmentation/README.md](../../../Augmentation/README.md#v4-遮挡块cutout--random-erasing)。

## 帧来源

本机（ROG）没有 release clean 2500 数据，也没有 `data-view`。预览改用本机已有的 RoboTwin 2.0 Aloha-AgileX **clean 设定本地 smoke 采集**：

- `/home/jiamo/NotAgain/RoboTwin/data/smoke/{beat_block_hammer,click_bell}/aloha_agilex/data/episode_000000{0,1}.hdf5`，共 4 条 episode；SHA256 记录在 [manifest.json](manifest.json)。
- `scene_info.json` 中墙/桌纹理为 null、`cluttered_table_info` 为空，即 clean 设定。
- 这些文件**不是 release 数据**：HDF5 布局为采集器格式 `vision/cam_*/colors`（`data_format_version` v1.0），不是 release 的 `observation/*_camera/rgb`。三相机均为 320×240。视角与官方评测 clean 帧一致：对照 [click_bell 诊断预览](../../diagnostics/click-bell-clean-k-20261019/preview.png)，头部视角相同，腕部画面左下方都有指尖。
- 没有使用仓库已有预览图，因为本地 smoke 帧是未合成的原始三相机画面。

## 前后对比图

每张图 4 行 × 3 列（`camera_top` / `camera_wrist_left` / `camera_wrist_right`）：

| 行 | 设置 |
| --- | --- |
| original | 原始帧 |
| V4, no idle focus | `idle_arm=None`；腕部仍按 `gripper_front_p=0.3` 随机偏向夹爪前方 |
| V4, idle arm = left | `idle_arm='left'`，闲置手偏置必定触发 |
| V4, idle arm = right | `idle_arm='right'`，闲置手偏置必定触发 |

为看清放置效果，预览覆盖了以下参数：`occlusion.p=1`、`occlusion.bias.idle_focus_p=1`、`color.p=0`、`geometric.p=0`。其余参数取自 `finetune_v4_occlusion.yaml`，训练使用 YAML 原值。seed 42、epoch 0，sample index 等于组号，所以同一组内各行的块形状、大小和填充相同，只有偏置相机的位置不同。青色细框是增强之后画上的偏置区域标注，不属于增强输出。

| 文件 | 帧 |
| --- | --- |
| [group1](group1_beat_block_hammer_episode_0000000_t038.png) | beat_block_hammer ep0，第 38/116 帧，右手抓锤 |
| [group2](group2_beat_block_hammer_episode_0000001_t040.png) | beat_block_hammer ep1，第 40/112 帧，左手抓锤 |
| [group3](group3_click_bell_episode_0000000_t030.png) | click_bell ep0，第 30/79 帧，左手按铃 |
| [group4](group4_click_bell_episode_0000001_t030.png) | click_bell ep1，第 30/75 帧，右手按铃 |

逐张目视核对结果：

- 块内为 R=G=B 纯深色或逐像素彩色噪声，没有明暗、阴影或纹理，边缘清晰。
- 块会盖住桌面、墙、机械臂和任务物体。
- 闲置手行：头部块中心都在该手一侧（左手=画面左半），且 y≥0.3；该手腕部块中心都在区域内。另一只腕部不加偏置（例如 group1 右腕在第 2、3 行位置不同，原因是第 2 行触发了 gripper_front，第 3 行该腕属于活动手、不加偏置）。
- 教师图像由脚本断言与原图逐位相同。

## 腕部区域核对

[wrist-region-check.png](wrist-region-check.png)：蓝框是建议值 `[0.15, 0.2, 0.85, 0.85]`，绿框是采用值 `[0.30, 0.15, 0.95, 0.85]`，底图取自有物体可见的真实腕部帧。

统计方法：对 4 条 episode 两个腕部相机的全部帧，取彩色（chroma>45）或很暗（max<70）的像素，去掉底部 15% 的指尖带并做开运算；物体面积≥3% 的帧计入，共 286 帧，计算像素质心。

- 质心 x 的 p5/p25/p50/p75/p95 = 0.62/0.65/0.71/0.86/0.90，y = 0.21/0.32/0.53/0.67/0.69。
- 落在建议框内的比例为 0.706，落在采用框内的比例为 1.0；两框面积都是 0.455。
- 可见指尖固定在 x≈0.25–0.34、y≥0.91，两个腕部相机布局相同。

这只是 2 个任务的本地 smoke 数据，正式训练前应在 release 腕部帧上复核。

## 复现

```bash
python Results/augmentation/v4-occlusion-20261020/preview.py \
  --smoke-root /home/jiamo/NotAgain/RoboTwin/data/smoke --output /new/empty/dir
```

使用 Python 3.12.3、torch 2.8.0+cpu、numpy 1.26.4、opencv-python-headless 4.11.0.86、h5py 3.14.0 的独立 venv。输出先写入新目录，再复制到本目录。`manifest.json` 记录 `augment.py`、配置和每个输出文件的 SHA256。
