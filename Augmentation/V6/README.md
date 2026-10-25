# V6 规律噪声增强

本次新增的强视觉增强版本命名为 [V7](../V7/README.md)，独立配置与样本门控入口位于 `Augmentation/V7/`；V6 默认配置继续保留。

本次选定的正式 V6 增强方案。独立 CPU 模块，保留原预览的图像运算、默认概率和随机采样结果。入口为 `V6Augment`，兼容入口为 `SampleAugment`；配置字段使用 `regular_noise`。

每个相机生成一张 RGB 规律噪声场，覆盖整帧，并使用原图自身亮度调制：

```text
student = (1 - alpha) * image + alpha * regular_noise * luminance
luminance = mean_channels(image) / max(mean_all(image), 1)
```

规律噪声 → 小范围几何变换 → 色彩扰动 → 色温、运动模糊、JPEG → 遮挡块。规律噪声默认触发概率为 0.3，alpha 为 0.1–0.3，保留全部 15 类程序图案。当前帧和未来帧共享参数；每个相机使用独立随机流。teacher 从增广前图像生成，只做相同几何变换；颜色、噪声、模糊、压缩和遮挡不会进入深度或 DINO teacher。

```python
from pathlib import Path
import yaml
from Augmentation.V6 import V6Augment

config = yaml.safe_load(Path("Augmentation/V6/config.yaml").read_text())
context = V6Augment(config, seed=42, epoch=0, index=100)
# current/future: {"camera_top": CHW_tensor, ...}，RGB 像素范围为 0..255。
# 如有归一化动作块，在 apply_pair 前调用 context.observe_actions(item)。
student, teacher, future_student, future_teacher = context.apply_pair(current, future)
```

`config.yaml` 是增强配置本身；接入训练时放到 `data.aug` 下，并关闭上游 `image_augment`，避免重复增强。模块保留 `enabled`、`sample_enabled`、`seen_index`、`observe_actions`、`perturb_state` 等接入接口。`Training/prepare.py` 在 `data.aug.profile: v6` 时安装此模块，其他训练配置继续使用历史实现。正式续训入口为 `Training/configs/finetune_v6.yaml`：原 baseline 8000 → 9500，50 tasks × 50 clean episodes，每 500 步保存。

固定随机流的字节编码保持不变，确保改名后同一 seed/epoch/index 的图像、遮挡位置与后续指令抽样一致。模块只接受程序生成的规律噪声，不读取图案素材目录，也不插入物体。

依赖：Python、PyTorch、NumPy、OpenCV、Pillow、PyYAML；调用完整 clean 数据索引验证时另需 pandas 与 parquet 引擎。运行检查：

```bash
python -m unittest Augmentation.V6.test_v6
```

源代码版本、文件哈希和逐像素对照结果见 [provenance.json](provenance.json)。

## 方案定位与规则边界

本项目按本次用户决策将原版 V6 作为正式增强训练方案，采用完整 15 类 `procedural_v2` 规律噪声，未采用 line erasing 或条带线组版本。全图 overlay 没有 segmentation、背景源替换、物体 Copy-Paste 或 sim 资产修改。规则依据及剩余解释边界见 [方案说明](../../Competition/Rules/v6-augmentation-decision.md)：这是团队方案选择，不表示主办方已对全部程序图案逐项认证。

```bash
# paths.env 中 RESUME_CHECKPOINT 指向原 baseline global_step_8000 完整 DCP。
export LINGBOT_PATHS_FILE=/absolute/path/to/paths.env
bash Training/launch.sh --profile finetune_v6 --run-dir /absolute/new-v6-run
```

使用 8 GPU、BF16、Muon、compile、seed42，mbs16 × accum8、global batch1024；scheduler horizon 保持50000。恢复 model、optimizer、scheduler、dataloader 和已保存 RNG。旧 8k checkpoint 的非 Torch CPU RNG 若未保存，不能宣称恢复了不存在的随机状态。
