# V7 强视觉增强

V7 是本次 `strong_history` 对照组使用的强增广版本。复用 V6 规律噪声及确定性随机流，打包当前部署的像素实现和样本门控；版本名称为 V7，底层兼容配置仍使用 `profile: v6` 与 `strong_visual`。

每个样本有 10% 概率保留原图，90% 进入增强分支。下表概率均为进入增强分支后的条件概率。

| 操作 | 概率 | 参数 |
| --- | --- | --- |
| 色彩 / 色温 | 80% | 亮度 0.25–1.10；对比度 0.5–1.5；饱和度 0.4–1.6；色温偏移 −0.15–0.15 |
| 缩放 / 平移 | 50% | 缩放 0.90–1.10；平移不超过 6%；边缘补黑 |
| 矩形遮挡请求 | 每相机 95% | 1–3 块；单块面积 2–10%；纯色、马赛克、像素噪声等概率 |
| 高斯噪声 / 椒盐噪声 | 50% / 15% | 像素 sigma 3–12；椒盐比例 0.001–0.01 |
| 高斯模糊 / 运动模糊 | 25% / 10%，互斥 | sigma 0.3–1.5、核 5；运动核长度 3–7 |
| JPEG | 30% | 沿用已有质量 40–90 |
| V6 regular noise | 30% | `procedural_v2`；alpha 0.1–0.3 |

矩形保护区由当前与未来 RGB 帧的 Lab 颜色和边缘启发式取并集；找不到安全区域时跳过，95% 是请求概率。该保护区不是语义分割准确性的保证。实现仅做像素退化与遮挡，不读取仿真 segmentation 或替换 sim 资产。规则依据见 [仿真规则](../../Competition/Rules/simulation-rules.md) 与 [V6 方案说明](../../Competition/Rules/v6-augmentation-decision.md)。

## 使用

`config.yaml` 是独立的增强配置快照，与本次 `visual_control_10500` 的 `data.aug` 相同。`create_context` 包含原图门控和原有指令替换门控；直接调用底层 `V6Augment.apply_pair` 只执行已经进入增强分支的图像运算。

```python
from pathlib import Path
import yaml
from Augmentation.V7 import create_context

config = yaml.safe_load(Path('Augmentation/V7/config.yaml').read_text())
context = create_context(config, seed=42, epoch=0, index=100)
if context is None:
    outputs = (current, current, future or {}, future or {})
else:
    outputs = context.apply_pair(current, future)
```

`current` / `future` 为相机名到 RGB CHW tensor 的映射，像素范围 0–255。返回 student、teacher、future student、future teacher；teacher 只应用与 student 相同的几何变换。当前与未来帧共享增强参数，输入 tensor 不原地修改。评测时传入 `policy_eval=True`。

训练接入沿用原始 mixture：50% visual-clean，其余 50% 中 V6/B/C 分别独立以 0.7/0.7/0.3 触发。V7 图像门控替换为原 visual-clean 内另取 20% 得到全局 10% clean；token B/C 与文本替换继续使用原门控。不要再额外乘一次 90% 图像概率。历史、状态、优化器及任务采样策略由训练配置负责，不属于图像模块。

## 文件与验证

- `Augmentation/V7/`：V7 版本入口、配置和说明。
- `Augmentation/V6/augment.py`、`strong_visual.py`：当前部署复用的图像实现。
- `Training/input_perturbation/gating.py`：共享确定性样本门控。

依赖：PyTorch、NumPy、OpenCV、Pillow、PyYAML。

```bash
python -m unittest Augmentation.V6.test_v6 Augmentation.V6.test_strong_visual
```
