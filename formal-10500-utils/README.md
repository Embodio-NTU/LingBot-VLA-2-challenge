# formal——10500 utils

`lingbot-hard-p1p2-v6-9500-11500-20261021/global_step_10500` 的训练配套资源与历史推理实现。供已经收到完整 checkpoint 的机器恢复正确的模型加载和评测设置。目录使用 ASCII 名称 `formal-10500-utils`，便于命令行操作。

这里冻结的是实际部署文件，包含当时未提交的训练补丁；不能用仓库根目录下后续修改过的 `Training/`、`RTC/` 替换。本包不含 checkpoint、基座权重、训练 episode、仿真资产或凭据。`formal` 是资源包名称，不表示比赛合规认证或官方评测结果。

## 对应版本与内容

训练部署记录的 Git 提交是 `8ec785a`，但它不是完整训练版本：当时还有未提交修改和新增文件，见 `evidence/training-worktree-status.txt`。本包从实际运行目录和部署目录逐文件取回，并保留 SHA256；29 个原始训练交付文件全部匹配。

| 目录 | 用途 |
| --- | --- |
| `training-source/` | 实际运行时已经应用补丁的源码，包含自定义模型与 DCP 加载器 |
| `training-repo/Training/`、`training-repo/Augmentation/` | 当时的入口、补丁、V6 增强、输入扰动、采样逻辑、任务清单及 clean 统计 |
| `run/` | 原始训练 YAML、CLI 配置、provenance、机器人配置 |
| `model_assets/` | 训练保存的 VLA 模型配置及处理器文件 |
| `tokenizer/` | 实际 Qwen3-VL 配置和 tokenizer；供 `AutoConfig`/处理器加载 |
| `inference-source/` | 历史 native 推理源码，与训练源码分别保留 |
| `historical-evaluation/` | 当时的导出器、部署 wrapper、RTC 实现及推理计划 |
| `evidence/` | 文件来源及哈希、DCP 结构、native 导出逐张量核验与分片哈希 |

`model_assets/config.json` 是 VLA 配置，不能当作 Qwen `AutoConfig` 使用；后者应指向 `tokenizer/`。训练与推理的 normalization 完全相同，SHA256 为 `bccf8d00c0bae955802c9d9522383b8f38761e568af6a49852b64184f095a4bc`。

冻结文件保留原始机器路径，作为证据；运行时用下面的工具在新目录生成本机配置。`training-repo/` 是训练相关子树，不是完整仓库（没有完整 `Competition/` 等依赖），不要直接在该子树运行 `prepare.py` 重新拼装；已准备好的精确版本是 `training-source/`。

## 兼容性问题的原因

1. `require_sample_gates` 是训练版本支持的 `input_perturbation` 选项；旧代码会拒绝它。本包的训练配置校验器和模型实现均支持此选项。
2. `input_mixture` 是 checkpoint extra-state 中的训练混合状态；对应配置在 `data.aug.mixture`。不要把它塞入 `train.input_perturbation`。
3. 模型 DCP 有 1713 个张量，其中 5 个是训练输入扰动参数：`model.input_perturbation.null_state`（55）、`mask_embedding`（2560）和 `deepstack_masks.0/1/2`（各2560）。冻结实现的 `perturb_state`、`perturb_visual` 在 eval 模式直接返回输入，CPU 回归覆盖了恒等性和不消耗 RNG。

完整自定义模型路线需要使用 `training-source/`、训练保存的 VLA 配置、全部 1713 个张量，并调用 `.eval()`。不要把完整 DCP 直接喂给只接受标准模型的 strict loader。

下面提供历史 native 导出路线：只排除经过核验的这 5 个训练专用参数，将其名称、形状和统计写入证据；剩余 1708 个张量必须与基座 keys/shapes 完全一致，并通过 finite 检查和 safetensors 精确回读。原始 DCP 始终保留。本包的封装还要求输出分片 SHA256 与历史导出一致，不会静默忽略任意未知参数。

## 在目标 Linux 机器使用

先切换到含本包的 Git 提交，再在已有的独立模型环境执行。环境基线是 Python 3.12、PyTorch 2.8.0+cu128、CUDA 12.8；依赖记录见 `training-source/requirements.txt`（包括 safetensors 0.5.3）。推理还需要匹配的 FlashAttention2。不要自动升级共享环境；依赖记录不是目标机器已经安装完成的证明。

先设置绝对路径，`FORMAL_WORK` 必须是允许写入的新工作位置：

```bash
export FORMAL_PACKAGE="$(pwd)/formal-10500-utils"
export FORMAL_CKPT=/data/checkpoints/lingbot-hard-p1p2-v6-9500-11500-20261021/global_step_10500
export FORMAL_BASE=/absolute/path/to/lingbot-vla-v2-6b
export FORMAL_WORK=/absolute/path/to/new-formal-10500-work

python "$FORMAL_PACKAGE/verify.py" --checkpoint "$FORMAL_CKPT"
```

包校验覆盖 885 个冻结文件、29 个原始交付文件和训练 provenance 中全部111个源码/配置文件。checkpoint 校验覆盖 model/optimizer metadata、8 个 rank extra-state 的 SHA256、分片数量/总大小，以及完整目录的 266 个文件、52,645,422,108 字节；这一步不逐个哈希 DCP 数据分片。`training-preflight-10500.json` 是历史磁盘空间预检，不是完整传输文件清单；以 `SOURCE_STRUCTURE.json` 和上述完整目录校验为准。

在 CPU 上导出（显式隐藏 GPU）：

```bash
CUDA_VISIBLE_DEVICES="" python "$FORMAL_PACKAGE/export_native.py" \
  --checkpoint "$FORMAL_CKPT" \
  --base-model "$FORMAL_BASE" \
  --output "$FORMAL_WORK/native-10500"

python "$FORMAL_PACKAGE/prepare_inference.py" \
  --weights "$FORMAL_WORK/native-10500" \
  --output "$FORMAL_WORK/deployment"
```

`--base-model` 指向原始 `robbyant/lingbot-vla-v2-6b` 的 safetensors 目录，仅用于预期参数结构校验。导出会读入完整模型，需预留充足 CPU RAM 和额外约 25.5 GB 输出空间。使用受信任的已传输 checkpoint；历史导出器会反序列化 extra-state。不要使用 `python -O`。新输出目录不得已存在；失败产物不会自动删除，重试请换新目录。

如果已有历史 native 导出，可以跳过重新导出，直接用 `prepare_inference.py --weights ...`。它会完整读取 7 个分片并核对历史 SHA256，检查索引后创建配置和符号链接。也可以单独运行 `verify.py --weights ...`。本包默认要求相同的历史分片字节格式；不同序列化版本造成的哈希差异应核查，不应绕过检查。

`prepare_inference.py` 仅重定位 normalization、robot config、tokenizer 和模型路径；其余推理设置保持历史值。原始 inference YAML 中未使用的训练数据、teacher、恢复路径属于历史记录，不是继续训练配置。完整续训还需原始数据和 teacher 资产，并明确调整恢复步数等参数。

## 启动历史策略服务

以下命令由目标机器操作者确认空闲 GPU 后运行。`FORMAL_GPU` 不设默认值；不要使用已被占用的 GPU 2。本次打包没有启动 GPU 评测。

```bash
export FORMAL_GPU=<已分配的空闲GPU编号>
export RTC_CODE="$FORMAL_PACKAGE/historical-evaluation"
export RTC_MODEL_SOURCE="$FORMAL_PACKAGE/inference-source"
export RTC_MODEL_ENV=/absolute/path/to/existing/model-env
export RTC_DEPLOYMENT="$FORMAL_WORK/deployment"
export RTC_JOB="$FORMAL_WORK/server-cache"
export QWEN3VL_PATH="$RTC_DEPLOYMENT/Qwen3-VL-4B-Instruct-config"
export CUDA_HOME=/absolute/path/to/cuda-12.8

cd "$FORMAL_WORK"
CUDA_VISIBLE_DEVICES="$FORMAL_GPU" bash "$RTC_CODE/RTC/run_server.sh" \
  --deployment "$RTC_DEPLOYMENT" --source "$RTC_MODEL_SOURCE" \
  --output "$FORMAL_WORK/server-output" --checkpoint hard_p1p2_v6_10500 \
  --port 29100 --mode combined
```

`server-output` 必须是新目录。服务监听本机 `127.0.0.1`；跨机器访问使用已有 SSH 转发。客户端使用冻结版本的 `RTC.client.ChunkClient(mode="combined", k=35, policy_seed=0)`，逐 episode reset，并反馈实际执行的步数；具体观测/执行器接入见 `historical-evaluation/RTC/client.py` 与 `episode.py`。启动 server 本身不等于完成仿真评测。

历史协议是 H50、每次执行 k35、flow10、BF16、vision FA2、原始 text/action eager、不 compile；episode 内固定 seed0 噪声，并在归一化动作空间对15步重叠区 crossfade，未启用 RTC 梯度引导。直接运行默认官方策略会改变这个协议。

本包没有 RoboTwin 仿真环境、资产或完整历史 seed 文件；这些需在目标机器另行准备。`historical-evaluation/plan.original.json` 保留 seed manifest 哈希和历史计划。其 50任务 × clean/randomized × 10 回合是探索评测协议，不能代替官方要求的10000回合；新的评测应记录 seed、场景hash、精度、attention、有效性筛选和分母。

## 验证范围

`evidence/package-validation.json` 记录本次验证结果与未执行项目。冻结目录不做可移植性修改，所有新增工具在包根目录；`.gitattributes` 禁用换行转换以保持原始字节哈希。

```bash
python -B "$FORMAL_PACKAGE/test_utils.py" -v
```

该测试覆盖真实训练 YAML 的兼容性、DCP 参数命名层级、只改路径的部署重定位、拒绝覆盖，以及同大小权重损坏检测。完整 checkpoint 的重新导出和目标机器 GPU rollout 仍需目标操作者执行。
