# V4b 全局纹理叠加预览（2026-10-20）

> ⚠️ **V4b 待主办方确认，不得提交。** 全局纹理叠加可能被判为规则 §2.1.2 的背景纹理替换或风格迁移，见 [NOT_FOR_SUBMISSION](../../../Training/configs/finetune_v4b_global_texture.NOT_FOR_SUBMISSION)。

CPU 离线预览，**不是训练或评测结果**。算法与参数见 [Augmentation/README.md 的 V4b 一节](../../../Augmentation/README.md#v4b-全局纹理叠加待主办方确认不得提交)。

## 来源

- 纹理全部由 `procedural_v2` 程序生成，不读任何纹理目录或图片。
- 场景帧与 [V4 预览](../v4-occlusion-20261020/README.md)相同：本机 RoboTwin 2.0 Aloha-AgileX clean 设定的本地 smoke 采集，`/home/jiamo/NotAgain/RoboTwin/data/smoke/{beat_block_hammer,click_bell}/aloha_agilex/data/episode_000000{0,1}.hdf5`。它们**不是 release 数据**，SHA256 记录在 [manifest.json](manifest.json)。
- 每帧的闲置手按该 episode 中不动作的那只手人工设定，不是由动作块检测得到。

## 文件

| 文件 | 内容 |
| --- | --- |
| [families-new.png](families-new.png) | (a) 新增 7 个家族，每个 6 张，按 `make_texture` 实际返回的 256×256 原样显示 |
| [families-legacy.png](families-legacy.png) | (a) 沿用的 8 个家族，每个 6 张（缩到 192 px） |
| `sampled_group1`–`4` | (b) 同一样本的 V4 与 V4b，按 YAML 训练概率；样本号 100×组号 + 0…3，连续取号，没有挑选 |
| `forced_group1`–`4` | (b) 同一样本的 V4 与 V4b，V4b 的 `texture.p` 强制为 1，其余仍按 YAML；样本号为组号、组号 +10、组号 +20 |

每张对比图第一行是原图，之后每两行一组：上面是 V4，下面是同一样本号的 V4b。V4b 行标签写明每个相机实际抽到的家族和 alpha，没触发时写 "texture off = V4"。脚本断言：

- 两者的 geom、color、photometric 参数相同；
- 未触发纹理时 V4b 与 V4 逐位相同；
- 教师图像等于"只做几何"的结果。

## 逐张目视核对结果

- 新增家族外观符合设计：木纹有年轮和板缝，大理石为方向性细脉，瓷砖带缝，织物为平纹或斜纹，水磨石有彩色碎石或细斑点，拉丝金属有单向细纹，纯色只有轻微噪声。颜色都在木色、灰、米、浅色和低饱和织物色范围内。
- 沿用的 8 种与 V2b 相同：颜色饱和（紫、粉、绿、蓝等），平铺接缝可见。
- 叠加覆盖整幅画面，没有分割线；桌面、墙、机械臂、物体和遮挡块以外的区域都被叠加。alpha 0.1–0.3 下大多是淡纹理，`fine dots`、`plain` 这类几乎只表现为整体色调变化。
- 黑色机械臂等暗处因为乘了图像自身亮度，变化很小；明暗和边缘保留。
- 遮挡块在纹理之后施加，块内仍是纯色或噪声。
- 训练概率抽样的 16 个样本中有 4 个触发纹理。

## 复现

```bash
python Results/augmentation/v4b-global-texture-20261020/preview.py \
  --smoke-root /home/jiamo/NotAgain/RoboTwin/data/smoke --output /new/empty/dir
```

环境同 V4 预览（独立 venv：Python 3.12.3、torch 2.8.0+cpu、numpy 1.26.4、opencv-python-headless 4.11.0.86、h5py 3.14.0）。脚本复用 V4 预览脚本的读帧与拼图函数。输出先写入新目录，再复制到本目录；`manifest.json` 记录 `augment.py` 与两份配置的 SHA256、每个样本抽到的家族和 alpha、每个输出文件的 SHA256。
