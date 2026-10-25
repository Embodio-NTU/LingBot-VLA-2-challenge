# 当前 augmentation

正式新增方案为 [V6 完整规律噪声增强](V6/README.md)，使用全图程序 `regular_noise`，不含 line erasing、背景分割或物体贴图。通过 `finetune_v6` 从原 baseline 8000 续训至 9500；方案判断与披露见 [V6 说明](../Competition/Rules/v6-augmentation-decision.md)。

保留当前 V2b 部署算法：`d148a77a7b72c179c7503d3aa8719b603a009c20` 加相机键名前缀适配。正式参数在 [finetune_v2b.yaml](../Training/configs/finetune_v2b.yaml)。包含 procedural overlay、三相机干扰物、基于归一化动作的闲置手臂检测，teacher 仅做相同几何变换。

| 文件 | 用途 |
| --- | --- |
| `augment.py` | 当前增强实现，保留部署版本的兼容分支 |
| `integration.patch` | 对固定官方源码的六文件接入补丁 |
| `build_distractors.py` | 从 SHA256 校验的 clean 轨迹首帧构建干扰物库 |
| `test_augmentation.py` | 27 项 CPU 回归，包括 2500 条轨迹映射、动作标签及 teacher 一致性 |

`Training/prepare.py` 自动复制官方源码、应用补丁并放入 `augment.py`，不依赖旧 reference 或旧 package。外部 clean 数据通过生成的 `data-view/` 接入，因此 episode 清单及原始数据哈希不需要改写。干扰物库路径由 `DISTRACTOR_LIBRARY` 显式配置；程序生成纹理不需要 seen/unseen 纹理目录。V2b 保留 `NOT_FOR_SUBMISSION` 标记。

深度与 DINO 未来预测的 teacher 图像来自 `pil_images`（当前帧）和 `future_pil_images`（未来帧）。V6 / V7 对这些 clean 图像复用学生的几何参数（裁剪、缩放、平移及边界填充），仅学生接收颜色、规律噪声、模糊、JPEG 和遮挡。接入层在学生的增广和 processor 运行前复制 teacher 图像；旧 `image_augment` 分支仅含色彩变换，也遵循该隔离方式。

无需训练数据或教师权重的集成回归：`python -m unittest Augmentation.test_teacher_pipeline Augmentation.V6.test_v6 Augmentation.V6.test_strong_visual`。测试在临时源码上应用真实接入补丁；新实现由下一次 `Training/prepare.py` 生成的运行目录采用。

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

无物体贴图消融使用 [finetune_v2b_no_objects.yaml](../Training/configs/finetune_v2b_no_objects.yaml)：普通贴图和闲置手定向贴图均关闭，不需要物体素材库。新增回归在闲置手为左/右/无的情况下强制开启 overlay，禁止增强路径读取 HDF5 颜色、分割掩码或素材库，并检查三相机当前/未来帧和 teacher 一致性。
